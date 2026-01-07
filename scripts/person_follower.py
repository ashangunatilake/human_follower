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
def robust_zone_depth(depth_img, x0, x1, y0, y1):
    """Return robust min depth (meters) inside ROI"""
    roi = depth_img[y0:y1, x0:x1].astype(np.float32)
    roi = roi[np.isfinite(roi)]
    roi = roi[roi > 0]

    if roi.size < 50:
        return None

    d = float(np.percentile(roi, 5))
    if d > 20.0:   # mm → m
        d /= 1000.0
    if 0.05 < d < 10.0:
        return d
    return None


# =========================================================
class PersonFollower:

    def __init__(self):
        rospy.init_node("person_follower")
        rospy.loginfo("[PersonFollower] Node started")

        # ================= PARAMETERS =================
        self.target_dist = 1.5
        self.deadband = 0.12

        self.image_width = 640
        self.image_center = self.image_width // 2

        self.k_ang = 1.2
        self.max_ang = 0.6

        self.max_lin = 0.28
        self.max_rev = 0.10
        self.min_lin = 0.04

        self.dist_scale = 1.4
        self.obstacle_thresh = 0.6

        self.timeout_s = 1.0
        self.target_hold = 0.5

        # ---- smoothing / jerk control ----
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
        self.avoiding = False

        self.prev_lin = 0.0
        self.prev_ang = 0.0

        # temporal filtering
        self.center_depth_hist = deque(maxlen=5)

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
            self.person_x = int(msg.data)
            self.last_valid_x = self.person_x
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
    def spin(self):
        while not rospy.is_shutdown():
            now = rospy.Time.now()

            # =================================================
            # Gesture gate
            # =================================================
            if not self.follow_enabled:
                self.prev_lin *= 0.8
                self.prev_ang *= 0.8
                self.cmd_pub.publish(Twist())
                self.reason_pub.publish(String("STOP: waiting for START gesture"))
                self.rate.sleep()
                continue

            # =================================================
            # Target hold
            # =================================================
            if self.person_x is None:
                if (now - self.last_seen).to_sec() < self.target_hold:
                    self.person_x = self.last_valid_x
                else:
                    self.cmd_pub.publish(Twist())
                    self.reason_pub.publish(String("STOP: target lost"))
                    self.rate.sleep()
                    continue

            # =================================================
            # Depth check
            # =================================================
            if self.depth_img is None:
                self.cmd_pub.publish(Twist())
                self.reason_pub.publish(String("STOP: no depth"))
                self.rate.sleep()
                continue

            h, w = self.depth_img.shape

            # =================================================
            # MASK PERSON REGION (do not treat human as obstacle)
            # =================================================
            mask = np.ones_like(self.depth_img, dtype=bool)
            px = int(np.clip(self.person_x, 40, w - 40))
            mask[:, px-40:px+40] = False
            depth_masked = np.where(mask, self.depth_img, np.nan)

            # =================================================
            # OBSTACLE ZONES (ignore floor)
            # =================================================
            y0 = int(0.3 * h)
            y1 = int(0.7 * h)
            third = w // 3

            left = robust_zone_depth(depth_masked, 0, third, y0, y1)
            center = robust_zone_depth(depth_masked, third, 2*third, y0, y1)
            right = robust_zone_depth(depth_masked, 2*third, w, y0, y1)

            # temporal filtering
            if center is not None:
                self.center_depth_hist.append(center)

            center_filt = np.median(self.center_depth_hist) if len(self.center_depth_hist) >= 3 else None

            # =================================================
            # OBSTACLE AVOIDANCE
            # =================================================
            if center_filt is not None and center_filt < self.obstacle_thresh:
                self.avoiding = True

            if self.avoiding:
                lin_cmd = self.max_lin * (center_filt / self.obstacle_thresh) if center_filt else 0.05
                lin_cmd = np.clip(lin_cmd, 0.03, self.max_lin)

                # safe turn selection
                if left is None and right is None:
                    ang_cmd = 0.4
                elif left is None:
                    ang_cmd = -0.4
                elif right is None:
                    ang_cmd = 0.4
                else:
                    ang_cmd = 0.4 if right > left else -0.4

                if center_filt is None or center_filt > self.obstacle_thresh + 0.25:
                    self.avoiding = False

                lin = self.limit_acc(self.prev_lin,
                                     self.lowpass(self.prev_lin, lin_cmd, self.alpha_lin),
                                     self.max_lin_acc)
                ang = self.limit_acc(self.prev_ang,
                                     self.lowpass(self.prev_ang, ang_cmd, self.alpha_ang),
                                     self.max_ang_acc)

                self.prev_lin, self.prev_ang = lin, ang

                cmd = Twist()
                cmd.linear.x = lin
                cmd.angular.z = ang
                self.cmd_pub.publish(cmd)

                self.reason_pub.publish(String("AVOIDING obstacle"))
                self.rate.sleep()
                continue

            # =================================================
            # PERSON DISTANCE
            # =================================================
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

            # =================================================
            # CONTROL
            # =================================================
            u = (self.person_x - self.image_center) / self.image_center
            ang_cmd = np.clip(-self.k_ang * u, -self.max_ang, self.max_ang)

            if abs(err) < self.deadband:
                lin_cmd = 0.0
            else:
                lin_cmd = self.max_lin * np.tanh(self.dist_scale * err)
                if lin_cmd > 0:
                    lin_cmd = max(lin_cmd, self.min_lin)

            lin_cmd = np.clip(lin_cmd, -self.max_rev, self.max_lin)

            lin = self.limit_acc(self.prev_lin,
                                 self.lowpass(self.prev_lin, lin_cmd, self.alpha_lin),
                                 self.max_lin_acc)
            ang = self.limit_acc(self.prev_ang,
                                 self.lowpass(self.prev_ang, ang_cmd, self.alpha_ang),
                                 self.max_ang_acc)

            self.prev_lin, self.prev_ang = lin, ang

            cmd = Twist()
            cmd.linear.x = lin
            cmd.angular.z = ang
            self.cmd_pub.publish(cmd)

            self.reason_pub.publish(
                String(f"FOLLOW dist={dist:.2f} err={err:+.2f} v=({lin:.2f},{ang:.2f})")
            )

            self.rate.sleep()


# =========================================================
if __name__ == "__main__":
    try:
        PersonFollower()
    except rospy.ROSInterruptException:
        pass