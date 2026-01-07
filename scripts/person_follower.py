#!/usr/bin/env python3 
# -*- coding: utf-8 -*-

import rospy
import numpy as np
from collections import deque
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
        rospy.loginfo("[PersonFollower] Started with dynamic speed control")

        # ================= PARAMETERS =================
        self.target_dist = 1.5
        self.deadband = 0.15

        self.image_width = 640
        self.image_center = self.image_width // 2

        self.k_ang = 1.2
        self.max_ang = 0.6

        # ---- DYNAMIC SPEED PARAMETERS ----
        self.max_lin_base = 0.28      # Base maximum speed (close range)
        self.max_lin_far = 0.50       # Higher speed when far (NOTABLE increase)
        self.speed_transition_near = 1.2   # Distance where speed starts increasing
        self.speed_transition_far = 2.5    # Distance where max speed is reached
        
        self.max_rev = 0.10
        self.dist_scale = 1.6
        self.min_lin = 0.04

        # ---- IMPROVED OBSTACLE THRESHOLDS ----
        self.obstacle_critical = 0.35
        self.obstacle_close = 0.50
        self.obstacle_warn = 0.80
        self.obstacle_clear = 0.90

        # ---- SMOOTHING & CONTINUITY ----
        self.alpha_lin = 0.80
        self.alpha_ang = 0.70
        self.max_lin_acc = 0.040
        self.max_ang_acc = 0.10

        # NEW: Temporal filtering for distance measurements
        self.dist_history = deque(maxlen=5)
        self.last_valid_dist = None
        self.dist_timeout = 0.8

        # NEW: Target hold with gradual deceleration
        self.target_hold = 1.0
        self.decel_time = 0.3

        # ================= STATE =================
        self.person_x = None
        self.last_valid_x = None
        self.last_seen = rospy.Time(0)

        self.depth_img = None
        self.follow_enabled = False
        
        self.obstacle_state = "CLEAR"

        self.prev_lin = 0.0
        self.prev_ang = 0.0

        # NEW: Track when we last had valid depth
        self.last_valid_depth_time = rospy.Time(0)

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
        if not msg.data:
            # Clear history when stopping
            self.dist_history.clear()
            self.last_valid_dist = None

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
    def compute_dynamic_max_speed(self, dist):
        """
        Compute maximum linear speed based on distance to person
        Far away = higher speed, close = lower speed
        
        Returns: max_lin for current distance
        """
        if dist <= self.speed_transition_near:
            # Close range: use base speed
            return self.max_lin_base
        elif dist >= self.speed_transition_far:
            # Far range: use maximum speed
            return self.max_lin_far
        else:
            # Transition zone: smooth interpolation
            # Linear interpolation between base and far speeds
            ratio = (dist - self.speed_transition_near) / \
                    (self.speed_transition_far - self.speed_transition_near)
            return self.max_lin_base + ratio * (self.max_lin_far - self.max_lin_base)

    # =====================================================
    def get_filtered_distance(self, roi):
        """
        Extract and filter distance measurement with temporal smoothing
        Returns: distance in meters, or None if invalid
        """
        roi = roi[np.isfinite(roi)]
        roi = roi[roi > 0]

        # More lenient threshold - allow smaller ROIs
        if roi.size < 15:
            return None

        dist = float(np.median(roi)) / 1000.0
        
        # Sanity check
        if not (0.2 < dist < 5.0):
            return None

        # Add to history
        self.dist_history.append(dist)
        
        # Return median of recent measurements for smoothing
        if len(self.dist_history) >= 3:
            return float(np.median(list(self.dist_history)))
        else:
            return dist

    # =====================================================
    def evaluate_obstacle_state(self, left, center, right):
        """
        Determine obstacle state with hysteresis
        Returns: (state, min_dist, best_direction)
        """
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
        
        best_dir = self.choose_escape_direction(left, center, right)
        
        return new_state, min_dist, best_dir

    # =====================================================
    def choose_escape_direction(self, left, center, right):
        """
        Choose the best direction to turn for obstacle avoidance
        Returns: angular velocity command (positive = turn left)
        """
        turn_speed = 0.5
        
        if center is not None and center < self.obstacle_close:
            left_val = left if left is not None else 0.0
            right_val = right if right is not None else 0.0
            
            if left_val > right_val + 0.2:
                return turn_speed
            elif right_val > left_val + 0.2:
                return -turn_speed
            else:
                return turn_speed if left_val >= right_val else -turn_speed
        
        if left is not None and left < self.obstacle_close:
            return -turn_speed
        
        if right is not None and right < self.obstacle_close:
            return turn_speed
        
        return -turn_speed

    # =====================================================
    def handle_obstacle_avoidance(self, left, center, right, state, min_dist, best_dir):
        """
        Execute obstacle avoidance maneuver based on state
        Returns: (lin_cmd, ang_cmd, reason)
        """
        if state == "CRITICAL":
            lin_cmd = -0.08
            ang_cmd = best_dir
            reason = f"CRITICAL obstacle at {min_dist:.2f}m - REVERSING"
            
        elif state == "AVOIDING":
            lin_cmd = 0.0
            ang_cmd = best_dir
            reason = f"AVOIDING obstacle at {min_dist:.2f}m"
            
        elif state == "WARNING":
            lin_cmd = 0.08
            ang_cmd = best_dir * 0.5
            reason = f"WARNING obstacle at {min_dist:.2f}m - SLOWING"
            
        else:  # CLEAR
            return None, None, None
        
        return lin_cmd, ang_cmd, reason

    # =====================================================
    def compute_following_commands(self, dist, person_x, min_dist):
        """
        Compute linear and angular velocity commands for following
        WITH DYNAMIC SPEED SCALING based on distance
        Returns: (lin_cmd, ang_cmd)
        """
        err = dist - self.target_dist

        # ---------- angular ----------
        u = (person_x - self.image_center) / self.image_center
        ang_cmd = np.clip(-self.k_ang * u, -self.max_ang, self.max_ang)

        # ---------- DYNAMIC LINEAR with distance-based max speed ----------
        # Compute dynamic maximum speed based on current distance
        dynamic_max_lin = self.compute_dynamic_max_speed(dist)
        
        if abs(err) < self.deadband:
            lin_cmd = 0.0
        else:
            # Use dynamic max speed instead of fixed self.max_lin
            lin_cmd = dynamic_max_lin * np.tanh(self.dist_scale * err)
            if lin_cmd > 0:
                lin_cmd = max(lin_cmd, self.min_lin)

        # Clip with dynamic maximum
        lin_cmd = np.clip(lin_cmd, -self.max_rev, dynamic_max_lin)

        # Apply speed reduction based on obstacle proximity
        if min_dist is not None and min_dist < self.obstacle_warn:
            speed_factor = (min_dist - self.obstacle_close) / (self.obstacle_warn - self.obstacle_close)
            speed_factor = np.clip(speed_factor, 0.0, 1.0)
            lin_cmd *= speed_factor

        return lin_cmd, ang_cmd

    # =====================================================
    def publish_velocity(self, lin, ang):
        """Apply smoothing and publish velocity command"""
        # Smooth the commands
        lin = self.limit_acc(
            self.prev_lin,
            self.lowpass(self.prev_lin, lin, self.alpha_lin),
            self.max_lin_acc
        )
        ang = self.limit_acc(
            self.prev_ang,
            self.lowpass(self.prev_ang, ang, self.alpha_ang),
            self.max_ang_acc
        )

        self.prev_lin, self.prev_ang = lin, ang

        cmd = Twist()
        cmd.linear.x = lin
        cmd.angular.z = ang
        self.cmd_pub.publish(cmd)

        return lin, ang

    # =====================================================
    def spin(self):
        while not rospy.is_shutdown():
            now = rospy.Time.now()

            # ---------- gesture gate ----------
            if not self.follow_enabled:
                # Gradual stop instead of immediate
                if abs(self.prev_lin) > 0.01 or abs(self.prev_ang) > 0.01:
                    self.publish_velocity(0.0, 0.0)
                else:
                    self.cmd_pub.publish(Twist())
                self.reason_pub.publish(String("STOP: waiting for START"))
                self.rate.sleep()
                continue

            # ---------- target hold with gradual deceleration ----------
            if self.person_x is None:
                time_lost = (now - self.last_seen).to_sec()
                
                if time_lost < self.target_hold:
                    # Continue using last known position
                    self.person_x = self.last_valid_x
                    
                    # Start decelerating if person lost for a while
                    if time_lost > self.decel_time:
                        decel_factor = 1.0 - (time_lost - self.decel_time) / (self.target_hold - self.decel_time)
                        decel_factor = max(0.0, decel_factor)
                        
                        # Gradually slow down
                        lin_cmd = self.prev_lin * decel_factor
                        ang_cmd = self.prev_ang * decel_factor
                        self.publish_velocity(lin_cmd, ang_cmd)
                        self.reason_pub.publish(String(f"COASTING: person lost {time_lost:.1f}s"))
                        self.rate.sleep()
                        continue
                else:
                    # Fully lost - gentle stop
                    self.publish_velocity(0.0, 0.0)
                    self.reason_pub.publish(String("STOP: target lost"))
                    self.rate.sleep()
                    continue

            # ---------- depth availability check ----------
            if self.depth_img is None:
                # Use last valid distance if available and recent
                if (self.last_valid_dist is not None and 
                    (now - self.last_valid_depth_time).to_sec() < self.dist_timeout):
                    dist = self.last_valid_dist
                else:
                    self.publish_velocity(0.0, 0.0)
                    self.reason_pub.publish(String("STOP: no depth"))
                    self.rate.sleep()
                    continue
            else:
                # Try to get distance measurement
                h, w = self.depth_img.shape
                cx = int(np.clip(self.person_x, 40, w - 40))
                roi = self.depth_img[h//2-20:h//2+20, cx-20:cx+20]
                
                dist = self.get_filtered_distance(roi)
                
                if dist is not None:
                    self.last_valid_dist = dist
                    self.last_valid_depth_time = now
                else:
                    # Use last valid if recent enough
                    if (self.last_valid_dist is not None and
                        (now - self.last_valid_depth_time).to_sec() < self.dist_timeout):
                        dist = self.last_valid_dist
                    else:
                        # No valid depth - gentle slow down instead of hard stop
                        self.publish_velocity(self.prev_lin * 0.7, self.prev_ang * 0.8)
                        self.reason_pub.publish(String("COASTING: invalid depth ROI"))
                        self.rate.sleep()
                        continue

            # ---------- obstacle detection ----------
            left, center, right = depth_zones(self.depth_img)
            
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
                lin, ang = self.publish_velocity(lin_cmd, ang_cmd)
                self.reason_pub.publish(String(reason))
                self.rate.sleep()
                continue

            # ---------- NORMAL FOLLOWING MODE with DYNAMIC SPEED ----------
            lin_cmd, ang_cmd = self.compute_following_commands(
                dist, self.person_x, min_dist
            )
            
            lin, ang = self.publish_velocity(lin_cmd, ang_cmd)

            # Compute current max speed for display
            current_max = self.compute_dynamic_max_speed(dist)
            
            obs_info = f"L:{left:.2f} C:{center:.2f} R:{right:.2f}" if all(v is not None for v in [left, center, right]) else "N/A"
            self.reason_pub.publish(
                String(f"FOLLOW dist={dist:.2f} err={dist-self.target_dist:+.2f} v=({lin:.2f},{ang:.2f}) max={current_max:.2f} obs=[{obs_info}]")
            )

            self.rate.sleep()


# =========================================================
if __name__ == "__main__":
    try:
        PersonFollower()
    except rospy.ROSInterruptException:
        pass