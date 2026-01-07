#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import numpy as np
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, Bool, String
from cv_bridge import CvBridge


# =========================================================
def depth_zones(depth_img):
    """Robust min depth (m) for left / center / right zones with better filtering"""
    if depth_img is None:
        return None, None, None

    h, w = depth_img.shape
    third = w // 3

    zones = [
        depth_img[:, :third],           # left
        depth_img[:, third:2*third],    # center
        depth_img[:, 2*third:]          # right
    ]

    out = []
    for roi in zones:
        roi = roi.astype(np.float32)
        roi = roi[np.isfinite(roi)]
        roi = roi[roi > 0]

        if roi.size < 50:
            out.append(None)
            continue

        # Use 10th percentile for better obstacle detection
        # (5th percentile can be too noisy)
        d = float(np.percentile(roi, 10))
        
        # Convert from mm to m if needed
        if d > 20.0:
            d /= 1000.0
            
        # Valid range: 5cm to 10m
        if 0.05 < d < 10.0:
            out.append(d)
        else:
            out.append(None)

    return out[0], out[1], out[2]


# =========================================================
class PersonFollower:

    def __init__(self):
        rospy.init_node("person_follower")
        rospy.loginfo("[PersonFollower] Started with improved obstacle avoidance")

        # ================= PARAMETERS =================
        self.target_dist = 1.5
        self.deadband = 0.12

        self.image_width = 640
        self.image_center = self.image_width // 2

        self.k_ang = 1.2
        self.max_ang = 0.6

        self.max_lin = 0.28
        self.max_rev = 0.10

        self.dist_scale = 1.4
        self.min_lin = 0.04

        # ---- IMPROVED OBSTACLE THRESHOLDS ----
        self.obstacle_critical = 0.35   # STOP immediately
        self.obstacle_close = 0.50      # Start avoiding
        self.obstacle_warn = 0.80       # Start slowing down
        self.obstacle_clear = 0.90      # Safe to resume (hysteresis)

        self.timeout_s = 1.0
        self.target_hold = 0.5

        # ---- smoothing ----
        self.alpha_lin = 0.75
        self.alpha_ang = 0.65
        self.max_lin_acc = 0.035
        self.max_ang_acc = 0.08

        # ================= STATE =================
        self.person_x = None
        self.last_valid_x = None
        self.last_seen = rospy.Time(0)

        self.depth_img = None
        self.follow_enabled = False
        
        # IMPROVED: Three-level obstacle state
        self.obstacle_state = "CLEAR"  # CLEAR, WARNING, AVOIDING, CRITICAL

        self.prev_lin = 0.0
        self.prev_ang = 0.0

        self.bridge = CvBridge()

        # ================= ROS =================
        rospy.Subscriber("/follow_enable", Bool, self.cb_follow)
        rospy.Subscriber("/person/center_x", Int32, self.cb_person)
        rospy.Subscriber("/camera/depth/image_raw", Image, self.cb_depth)

        self.cmd_pub = rospy.Publisher(
            "/mobile_base/commands/velocity", Twist, queue_size=10
        )
        self.reason_pub = rospy.Publisher(
            "/follow/reason", String, queue_size=10
        )

        self.rate = rospy.Rate(10)
        self.spin()

    # =====================================================
    def cb_follow(self, msg):
        self.follow_enabled = msg.data

    def cb_person(self, msg):
        if msg.data >= 0:
            self.person_x = msg.data
            self.last_valid_x = msg.data
            self.last_seen = rospy.Time.now()
        else:
            self.person_x = None

    def cb_depth(self, msg):
        try:
            self.depth_img = self.bridge.imgmsg_to_cv2(msg, "passthrough")
        except Exception:
            self.depth_img = None

    # =====================================================
    def lowpass(self, prev, new, alpha):
        return alpha * prev + (1 - alpha) * new

    def limit_acc(self, prev, new, max_delta):
        return prev + np.clip(new - prev, -max_delta, max_delta)

    # =====================================================
    def evaluate_obstacle_state(self, left, center, right):
        """
        Determine obstacle state with hysteresis
        Returns: (state, min_dist, best_direction)
        """
        # Find minimum distance across all zones
        valid_dists = [d for d in [left, center, right] if d is not None]
        
        if not valid_dists:
            return "CLEAR", None, 0.0
        
        min_dist = min(valid_dists)
        
        # State machine with hysteresis
        if min_dist < self.obstacle_critical:
            new_state = "CRITICAL"
        elif min_dist < self.obstacle_close:
            new_state = "AVOIDING"
        elif min_dist < self.obstacle_warn:
            new_state = "WARNING"
        elif min_dist > self.obstacle_clear:
            new_state = "CLEAR"
        else:
            # Hysteresis zone: maintain current state
            new_state = self.obstacle_state
        
        # Determine best escape direction
        best_dir = self.choose_escape_direction(left, center, right)
        
        return new_state, min_dist, best_dir

    # =====================================================
    def choose_escape_direction(self, left, center, right):
        """
        Choose the best direction to turn for obstacle avoidance
        Returns: angular velocity command (positive = turn left)
        """
        # Default: turn right
        turn_speed = 0.5
        
        # If center is blocked but sides are clear, turn toward clearer side
        if center is not None and center < self.obstacle_close:
            left_val = left if left is not None else 0.0
            right_val = right if right is not None else 0.0
            
            # Turn toward the more open side
            if left_val > right_val + 0.2:  # Left is significantly clearer
                return turn_speed  # Turn left (positive)
            elif right_val > left_val + 0.2:  # Right is significantly clearer
                return -turn_speed  # Turn right (negative)
            else:
                # Both sides similar, turn toward the further one
                return turn_speed if left_val >= right_val else -turn_speed
        
        # If left is blocked, turn right
        if left is not None and left < self.obstacle_close:
            return -turn_speed
        
        # If right is blocked, turn left
        if right is not None and right < self.obstacle_close:
            return turn_speed
        
        # Default: turn right
        return -turn_speed

    # =====================================================
    def handle_obstacle_avoidance(self, left, center, right, state, min_dist, best_dir):
        """
        Execute obstacle avoidance maneuver based on state
        Returns: (lin_cmd, ang_cmd, reason)
        """
        if state == "CRITICAL":
            # STOP or reverse immediately
            lin_cmd = -0.08  # Slight reverse
            ang_cmd = best_dir
            reason = f"CRITICAL obstacle at {min_dist:.2f}m - REVERSING"
            
        elif state == "AVOIDING":
            # Turn in place or creep slowly
            lin_cmd = 0.0  # Stop forward motion
            ang_cmd = best_dir
            reason = f"AVOIDING obstacle at {min_dist:.2f}m"
            
        elif state == "WARNING":
            # Slow down significantly but continue
            lin_cmd = 0.08  # Slow creep
            ang_cmd = best_dir * 0.5  # Gentle turn
            reason = f"WARNING obstacle at {min_dist:.2f}m - SLOWING"
            
        else:  # CLEAR
            return None, None, None  # Normal following
        
        return lin_cmd, ang_cmd, reason

    # =====================================================
    def spin(self):
        while not rospy.is_shutdown():
            now = rospy.Time.now()

            # ---------- gesture gate ----------
            if not self.follow_enabled:
                self.prev_lin *= 0.8
                self.prev_ang *= 0.8
                self.cmd_pub.publish(Twist())
                self.reason_pub.publish(String("STOP: waiting for START"))
                self.rate.sleep()
                continue

            # ---------- target hold ----------
            if self.person_x is None:
                if (now - self.last_seen).to_sec() < self.target_hold:
                    self.person_x = self.last_valid_x
                else:
                    self.cmd_pub.publish(Twist())
                    self.reason_pub.publish(String("STOP: target lost"))
                    self.rate.sleep()
                    continue

            # ---------- depth ----------
            if self.depth_img is None:
                self.cmd_pub.publish(Twist())
                self.reason_pub.publish(String("STOP: no depth"))
                self.rate.sleep()
                continue

            # ---------- IMPROVED OBSTACLE DETECTION ----------
            left, center, right = depth_zones(self.depth_img)
            
            # Update obstacle state
            new_state, min_dist, best_dir = self.evaluate_obstacle_state(
                left, center, right
            )
            self.obstacle_state = new_state

            # Handle obstacle avoidance if needed
            avoid_result = self.handle_obstacle_avoidance(
                left, center, right, self.obstacle_state, min_dist, best_dir
            )
            
            if avoid_result[0] is not None:
                lin_cmd, ang_cmd, reason = avoid_result
                
                # Apply smoothing
                lin = self.limit_acc(
                    self.prev_lin,
                    self.lowpass(self.prev_lin, lin_cmd, self.alpha_lin),
                    self.max_lin_acc
                )
                ang = self.limit_acc(
                    self.prev_ang,
                    self.lowpass(self.prev_ang, ang_cmd, self.alpha_ang),
                    self.max_ang_acc
                )

                self.prev_lin, self.prev_ang = lin, ang

                # FIXED: Publish the calculated velocities, not zeros
                cmd = Twist()
                cmd.linear.x = lin
                cmd.angular.z = ang
                self.cmd_pub.publish(cmd)
                self.reason_pub.publish(String(reason))
                self.rate.sleep()
                continue

            # ---------- NORMAL FOLLOWING MODE ----------
            # Get distance to person
            h, w = self.depth_img.shape
            cx = int(np.clip(self.person_x, 40, w - 40))
            roi = self.depth_img[h//2-20:h//2+20, cx-20:cx+20]
            roi = roi[np.isfinite(roi)]
            roi = roi[roi > 0]

            if roi.size < 30:
                self.cmd_pub.publish(Twist())
                self.reason_pub.publish(String("STOP: invalid depth ROI"))
                self.rate.sleep()
                continue

            dist = float(np.median(roi)) / 1000.0
            err = dist - self.target_dist

            # ---------- angular ----------
            u = (self.person_x - self.image_center) / self.image_center
            ang_cmd = np.clip(-self.k_ang * u, -self.max_ang, self.max_ang)

            # ---------- dynamic linear ----------
            if abs(err) < self.deadband:
                lin_cmd = 0.0
            else:
                lin_cmd = self.max_lin * np.tanh(self.dist_scale * err)
                if lin_cmd > 0:
                    lin_cmd = max(lin_cmd, self.min_lin)

            lin_cmd = np.clip(lin_cmd, -self.max_rev, self.max_lin)

            # Apply speed reduction based on obstacle proximity
            if min_dist is not None and min_dist < self.obstacle_warn:
                # Gradually reduce speed as obstacles get closer
                speed_factor = (min_dist - self.obstacle_close) / (self.obstacle_warn - self.obstacle_close)
                speed_factor = np.clip(speed_factor, 0.0, 1.0)
                lin_cmd *= speed_factor

            # ---------- smooth ----------
            lin = self.limit_acc(
                self.prev_lin,
                self.lowpass(self.prev_lin, lin_cmd, self.alpha_lin),
                self.max_lin_acc
            )
            ang = self.limit_acc(
                self.prev_ang,
                self.lowpass(self.prev_ang, ang_cmd, self.alpha_ang),
                self.max_ang_acc
            )

            self.prev_lin, self.prev_ang = lin, ang

            cmd = Twist()
            cmd.linear.x = lin
            cmd.angular.z = ang
            self.cmd_pub.publish(cmd)

            obs_info = f"L:{left:.2f} C:{center:.2f} R:{right:.2f}" if all(v is not None for v in [left, center, right]) else "N/A"
            self.reason_pub.publish(
                String(f"FOLLOW dist={dist:.2f} err={err:+.2f} v=({lin:.2f},{ang:.2f}) obs=[{obs_info}]")
            )

            self.rate.sleep()


# =========================================================
if __name__ == "__main__":
    try:
        PersonFollower()
    except rospy.ROSInterruptException:
        pass