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
    """Robust min depth (m) for left / center / right zones"""
    if depth_img is None:
        return None, None, None

    h, w = depth_img.shape
    third = w // 3

    zones = [
        depth_img[:, :third],
        depth_img[:, third:2*third],
        depth_img[:, 2*third:]
    ]

    out = []
    for roi in zones:
        roi = roi.astype(np.float32)
        roi = roi[np.isfinite(roi)]
        roi = roi[roi > 0]

        if roi.size < 50:
            out.append(None)
            continue

        d = float(np.percentile(roi, 5))
        if d > 20.0:
            d /= 1000.0
        if 0.05 < d < 10.0:
            out.append(d)
        else:
            out.append(None)

    return out[0], out[1], out[2]


# =========================================================
class PersonFollower:

    def __init__(self):
        rospy.init_node("person_follower")
        rospy.loginfo("[PersonFollower] Started")

        # ================= PARAMETERS =================
        self.target_dist = 1.5
        self.deadband = 0.12

        self.image_width = 640
        self.image_center = self.image_width // 2

        self.k_ang = 1.2
        self.max_ang = 0.6

        self.max_lin = 0.28
        self.max_rev = 0.10

        self.dist_scale = 1.4      # dynamic speed gain
        self.min_lin = 0.04        # prevents stall

        self.obstacle_thresh = 0.6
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
        self.avoiding = False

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

            # ---------- obstacle ----------
            left, center, right = depth_zones(self.depth_img)

            if center is not None and center < self.obstacle_thresh:
                self.avoiding = True

            if self.avoiding:
                lin_cmd = 0.05
                # -------- safe obstacle turn decision --------
                if left is None and right is None:
                    ang_cmd = 0.4                     # default turn
                elif left is None:
                    ang_cmd = -0.4                    # turn LEFT (right side open)
                elif right is None:
                    ang_cmd = 0.4                     # turn RIGHT (left side open)
                else:
                    ang_cmd = 0.4 if right > left else -0.4


                if center is None or center > self.obstacle_thresh + 0.25:
                    self.avoiding = False

                lin = self.limit_acc(self.prev_lin,
                                     self.lowpass(self.prev_lin, lin_cmd, self.alpha_lin),
                                     self.max_lin_acc)
                ang = self.limit_acc(self.prev_ang,
                                     self.lowpass(self.prev_ang, ang_cmd, self.alpha_ang),
                                     self.max_ang_acc)

                self.prev_lin, self.prev_ang = lin, ang
                self.cmd_pub.publish(Twist(linear=Twist().linear, angular=Twist().angular))
                cmd = Twist()
                cmd.linear.x = lin
                cmd.angular.z = ang
                self.cmd_pub.publish(cmd)

                self.reason_pub.publish(String("AVOIDING obstacle"))
                self.rate.sleep()
                continue

            # ---------- distance ----------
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

            # ---------- smooth ----------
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
