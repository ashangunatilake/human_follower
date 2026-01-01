#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import mediapipe as mp

from sensor_msgs.msg import Image
from std_msgs.msg import Bool
from cv_bridge import CvBridge


class GestureControlNode:

    def __init__(self):
        rospy.init_node("gesture_control_node")
        rospy.loginfo("Skeleton-Based Gesture Control with Debug Started")

        self.bridge = CvBridge()

        # ---------------- PARAMETERS ----------------
        self.debounce_time = 1.5      # seconds
        self.last_cmd_time = 0.0
        self.follow_enabled = False

        # ---------------- MediaPipe ----------------
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        # ---------------- ROS ----------------
        rospy.Subscriber(
            "/camera/color/image_raw",
            Image,
            self.image_cb,
            queue_size=1
        )

        self.cmd_pub = rospy.Publisher(
            "/follow_enable",
            Bool,
            queue_size=1,
            latch=True
        )

        self.debug_pub = rospy.Publisher(
            "/skeleton/debug_image",
            Image,
            queue_size=1
        )

        rospy.loginfo("Right hand ↑ → START | Left hand ↑ → STOP")
        rospy.spin()

    # =====================================================
    def image_cb(self, msg):

        now = rospy.get_time()
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            return

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(frame_rgb)

        gesture_text = "NO GESTURE"

        if result.pose_landmarks:

            lm = result.pose_landmarks.landmark

            head_y = lm[self.mp_pose.PoseLandmark.NOSE].y
            left_wrist_y = lm[self.mp_pose.PoseLandmark.LEFT_WRIST].y
            right_wrist_y = lm[self.mp_pose.PoseLandmark.RIGHT_WRIST].y

            # ---------- Gesture logic ----------
            if now - self.last_cmd_time > self.debounce_time:

                if right_wrist_y < head_y:
                    self.follow_enabled = True
                    gesture_text = "RIGHT HAND → START"
                    self.cmd_pub.publish(Bool(True))
                    self.last_cmd_time = now

                elif left_wrist_y < head_y:
                    self.follow_enabled = False
                    gesture_text = "LEFT HAND → STOP"
                    self.cmd_pub.publish(Bool(False))
                    self.last_cmd_time = now

            # ---------- Draw skeleton ----------
            self.mp_draw.draw_landmarks(
                frame,
                result.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS
            )

        # ---------- Overlay status ----------
        status_text = "FOLLOWING" if self.follow_enabled else "STOPPED"
        color = (0, 255, 0) if self.follow_enabled else (0, 0, 255)

        cv2.putText(frame, f"STATUS: {status_text}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, color, 2)

        cv2.putText(frame, f"GESTURE: {gesture_text}",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 0), 2)

        # ---------- Publish debug image ----------
        self.debug_pub.publish(
            self.bridge.cv2_to_imgmsg(frame, "bgr8")
        )


if __name__ == "__main__":
    try:
        GestureControlNode()
    except rospy.ROSInterruptException:
        pass
