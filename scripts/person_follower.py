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
    """Return robust min depth (m) for left / center / right zones"""
    if depth_img is None:
        return None, None, None

    h, w = depth_img.shape
    third = w // 3

    zones = {
        "left": depth_img[:, :third],
        "center": depth_img[:, third:2*third],
        "right": depth_img[:, 2*third:]
    }

    out = {}
    for k, roi in zones.items():
        roi = roi.astype(np.float32)
        roi = roi[np.isfinite(roi)]
        roi = roi[roi > 0]

        if roi.size < 50:
            out[k] = None
            continue

        d = float(np.percentile(roi, 5))
        if d > 20.0:  # mm → m
            d /= 1000.0
        if d < 0.05 or d > 10.0:
            out[k] = None
        else:
            out[k] = d

    return out["left"], out["center"], out["right"]


# =========================================================
class PersonFollower(object):

    def __init__(self):
        rospy.init_node("person_follower")
        rospy.loginfo("[PersonFollower] Started")

        # ================= PARAMETERS =================
        self.target_dist = 1.5
        self.deadband = 0.15

        self.image_width = 640
        self.image_center = self.image_width // 2

        self.k_lin = 0.7
        self.k_ang = 1.2

        self.max_lin = 0.25
        self.max_ang = 0.6
        self.max_rev = 0.10

        self.timeout_s = 1.0
        self.target_hold_time = 0.5
        self.obstacle_thresh = 0.6

        # ---- smoothing / jerk control ----
        self.lin_alpha = 0.7
        self.ang_alpha = 0.6
        self.max_lin_acc = 0.04
        self.max_ang_acc = 0.08

        # ================= STATE =================
        self.person_x = None
        self.last_valid_x = None
        self.last_seen_person = rospy.Time(0)

        self.depth_image = None
        self.follow_enabled = False
        self.last_update = rospy.Time(0)

        self.prev_lin = 0.0
        self.prev_ang = 0.0

        self.want_stop = False
        self.stop_reason = ""
        self.avoiding = False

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
            self.last_seen_person = rospy.Time.now()
            self.last_update = rospy.Time.now()
        else:
            self.person_x = None

    def cb_depth(self, msg):
        try:
            self.depth_image = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding="passthrough"
            )
        except Exception:
            self.depth_image = None

    # ================= HELPERS =================
    def lowpass(self, prev, new, alpha):
        return alpha * prev + (1 - alpha) * new

    def limit_acc(self, prev, new, max_delta):
        delta = np.clip(new - prev, -max_delta, max_delta)
        return prev + delta

    # =====================================================
    def spin(self):
        while not rospy.is_shutdown():
            now = rospy.Time.now()

            # =================================================
            # NON-BLOCKING SOFT STOP (velocity decay)
            # =================================================
            if self.want_stop:
                lin = self.lowpass(self.prev_lin, 0.0, self.lin_alpha)
                ang = self.lowpass(self.prev_ang, 0.0, self.ang_alpha)

                lin = self.limit_acc(self.prev_lin, lin, self.max_lin_acc)
                ang = self.limit_acc(self.prev_ang, ang, self.max_ang_acc)

                cmd = Twist()
                cmd.linear.x = lin
                cmd.angular.z = ang
                self.cmd_pub.publish(cmd)

                self.prev_lin = lin
                self.prev_ang = ang

                self.reason_pub.publish(String(self.stop_reason))

                if abs(lin) < 0.01 and abs(ang) < 0.01:
                    self.want_stop = False

                self.rate.sleep()
                continue

            # =================================================
            # GESTURE GATE
            # =================================================
            if not self.follow_enabled:
                self.want_stop = True
                self.stop_reason = "STOP: waiting for START gesture"
                self.rate.sleep()
                continue

            # =================================================
            # TARGET HYSTERESIS
            # =================================================
            if self.person_x is None:
                dt = (now - self.last_seen_person).to_sec()
                if dt < self.target_hold_time and self.last_valid_x is not None:
                    self.person_x = self.last_valid_x
                else:
                    self.want_stop = True
                    self.stop_reason = "STOP: target lost"
                    self.rate.sleep()
                    continue

            if (now - self.last_update).to_sec() > self.timeout_s:
                self.want_stop = True
                self.stop_reason = "STOP: stale target data"
                self.rate.sleep()
                continue

            # =================================================
            # OBSTACLE AVOIDANCE (SIDE SLIDE)
            # =================================================
            left, center, right = depth_zones(self.depth_image)

            if center is not None and center < self.obstacle_thresh:
                self.avoiding = True

            if self.avoiding:
                lin_cmd = 0.05
                ang_cmd = 0.4

                if left is not None and left < self.obstacle_thresh:
                    ang_cmd = -0.4
                elif right is not None and right < self.obstacle_thresh:
                    ang_cmd = 0.4

                if center is None or center > self.obstacle_thresh + 0.2:
                    self.avoiding = False

                lin = self.lowpass(self.prev_lin, lin_cmd, self.lin_alpha)
                ang = self.lowpass(self.prev_ang, ang_cmd, self.ang_alpha)

                lin = self.limit_acc(self.prev_lin, lin, self.max_lin_acc)
                ang = self.limit_acc(self.prev_ang, ang, self.max_ang_acc)

                cmd = Twist()
                cmd.linear.x = lin
                cmd.angular.z = ang
                self.cmd_pub.publish(cmd)

                self.prev_lin = lin
                self.prev_ang = ang
                self.reason_pub.publish(String("AVOIDING obstacle"))

                self.rate.sleep()
                continue

            # =================================================
            # FOLLOW CONTROL
            # =================================================
            if self.depth_image is None:
                self.want_stop = True
                self.stop_reason = "STOP: no depth"
                self.rate.sleep()
                continue

            h, w = self.depth_image.shape
            cx = int(np.clip(self.person_x, 30, w - 30))
            cy = h // 2

            roi = self.depth_image[cy-20:cy+20, cx-20:cx+20]
            roi = roi[np.isfinite(roi)]
            roi = roi[roi > 0]

            if roi.size < 30:
                self.want_stop = True
                self.stop_reason = "STOP: invalid depth ROI"
                self.rate.sleep()
                continue

            dist = float(np.median(roi)) / 1000.0
            err = dist - self.target_dist

            # Angular control
            u_norm = (self.person_x - self.image_center) / float(self.image_center)
            ang_cmd = np.clip(-self.k_ang * u_norm, -self.max_ang, self.max_ang)

            # Linear control
            if abs(err) < self.deadband:
                lin_cmd = 0.0
            else:
                lin_cmd = self.k_lin * err

            lin_cmd = np.clip(lin_cmd, -self.max_rev, self.max_lin)

            # Smooth & limit
            lin = self.lowpass(self.prev_lin, lin_cmd, self.lin_alpha)
            ang = self.lowpass(self.prev_ang, ang_cmd, self.ang_alpha)

            lin = self.limit_acc(self.prev_lin, lin, self.max_lin_acc)
            ang = self.limit_acc(self.prev_ang, ang, self.max_ang_acc)

            cmd = Twist()
            cmd.linear.x = lin
            cmd.angular.z = ang
            self.cmd_pub.publish(cmd)

            self.prev_lin = lin
            self.prev_ang = ang

            self.reason_pub.publish(
                String(f"FOLLOWING dist={dist:.2f} err={err:+.2f} u={u_norm:+.2f}")
            )

            self.rate.sleep()


# =========================================================
if __name__ == "__main__":
    try:
        PersonFollower()
    except rospy.ROSInterruptException:
        pass
