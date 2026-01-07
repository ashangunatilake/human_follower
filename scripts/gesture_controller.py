#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import mediapipe as mp
import time

from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String, Int32MultiArray
from cv_bridge import CvBridge


class GestureControlNode:
    def __init__(self):
        rospy.init_node("gesture_control_node")
        rospy.loginfo("[GestureControl] Robust skeleton-based gesture controller started")

        self.bridge = CvBridge()

        # ================= PARAMETERS =================
        self.visibility_th = 0.6
        self.hold_time = 0.5          # seconds hand must stay raised
        self.debounce_time = 1.5      # seconds between commands

        self.last_cmd_time = 0.0
        self.right_raise_start = None
        self.left_raise_start = None

        self.follow_enabled = False

        # NEW: Tracking box from person tracker
        self.tracked_bbox = None
        self.latest_frame = None

        # ================= MEDIAPIPE =================
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.6,
            min_tracking_confidence=0.6
        )

        # ================= ROS =================
        rospy.Subscriber(
            "/camera/color/image_raw",
            Image,
            self.image_cb,
            queue_size=1
        )

        # NEW: Subscribe to bounding box from person tracker
        rospy.Subscriber(
            "/person/bbox",
            Int32MultiArray,
            self.bbox_cb,
            queue_size=1
        )

        self.cmd_pub = rospy.Publisher(
            "/follow_enable",
            Bool,
            queue_size=1,
            latch=True
        )

        self.reason_pub = rospy.Publisher(
            "/gesture/reason",
            String,
            queue_size=1
        )

        self.debug_pub = rospy.Publisher(
            "/gesture/debug_image",
            Image,
            queue_size=1
        )

        rospy.loginfo("Gestures:")
        rospy.loginfo("  RIGHT hand above shoulder → START following")
        rospy.loginfo("  LEFT  hand above shoulder → STOP following")

        rospy.spin()

    # =====================================================
    def bbox_cb(self, msg):
        """NEW: Receive bounding box from person tracker"""
        if len(msg.data) == 4:
            self.tracked_bbox = tuple(msg.data)
        else:
            self.tracked_bbox = None

    # =====================================================
    def visible(self, lm, idx):
        return lm[idx].visibility > self.visibility_th

    # =====================================================
    def is_point_in_bbox(self, x, y, bbox, img_w, img_h):
        """NEW: Check if normalized landmark is inside bbox"""
        if bbox is None:
            return False
        
        bx, by, bw, bh = bbox
        px = int(x * img_w)
        py = int(y * img_h)
        
        return (bx <= px <= bx + bw) and (by <= py <= by + bh)

    # =====================================================
    def landmarks_in_bbox(self, landmarks, bbox, img_w, img_h):
        """NEW: Check if key body landmarks are in the tracked person's bbox"""
        if bbox is None:
            return False
        
        # Check if torso center is in bbox
        lm = landmarks.landmark
        
        # Use multiple key points to verify it's the right person
        key_points = [
            self.mp_pose.PoseLandmark.NOSE,
            self.mp_pose.PoseLandmark.LEFT_SHOULDER,
            self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
        ]
        
        in_bbox_count = 0
        for point in key_points:
            if self.is_point_in_bbox(
                lm[point].x, 
                lm[point].y, 
                bbox, 
                img_w, 
                img_h
            ):
                in_bbox_count += 1
        
        # At least 2 out of 3 key points must be in bbox
        return in_bbox_count >= 2

    # =====================================================
    def image_cb(self, msg):
        now = time.time()

        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            return

        self.latest_frame = frame
        img_h, img_w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        gesture_text = "NO GESTURE"
        person_match = False

        if result.pose_landmarks:
            # NEW: Only process if landmarks belong to tracked person
            if self.tracked_bbox is not None:
                person_match = self.landmarks_in_bbox(
                    result.pose_landmarks, 
                    self.tracked_bbox, 
                    img_w, 
                    img_h
                )
            else:
                # No tracked person yet, skip gesture detection
                person_match = False

            if person_match:
                lm = result.pose_landmarks.landmark

                # --------- Torso gate (FULL BODY CHECK) ---------
                torso_ok = (
                    self.visible(lm, self.mp_pose.PoseLandmark.LEFT_SHOULDER) and
                    self.visible(lm, self.mp_pose.PoseLandmark.RIGHT_SHOULDER) and
                    (
                        self.visible(lm, self.mp_pose.PoseLandmark.LEFT_HIP) or
                        self.visible(lm, self.mp_pose.PoseLandmark.RIGHT_HIP)
                    )
                )

                if torso_ok:
                    # --------- Right arm consistency ---------
                    right_arm_ok = (
                        self.visible(lm, self.mp_pose.PoseLandmark.RIGHT_SHOULDER) and
                        self.visible(lm, self.mp_pose.PoseLandmark.RIGHT_ELBOW) and
                        self.visible(lm, self.mp_pose.PoseLandmark.RIGHT_WRIST)
                    )

                    # --------- Left arm consistency ---------
                    left_arm_ok = (
                        self.visible(lm, self.mp_pose.PoseLandmark.LEFT_SHOULDER) and
                        self.visible(lm, self.mp_pose.PoseLandmark.LEFT_ELBOW) and
                        self.visible(lm, self.mp_pose.PoseLandmark.LEFT_WRIST)
                    )

                    # --------- Joint Y positions ---------
                    rs_y = lm[self.mp_pose.PoseLandmark.RIGHT_SHOULDER].y
                    rw_y = lm[self.mp_pose.PoseLandmark.RIGHT_WRIST].y

                    ls_y = lm[self.mp_pose.PoseLandmark.LEFT_SHOULDER].y
                    lw_y = lm[self.mp_pose.PoseLandmark.LEFT_WRIST].y

                    # ================= RIGHT HAND → START =================
                    if right_arm_ok and rw_y < rs_y:
                        if self.right_raise_start is None:
                            self.right_raise_start = now
                        elif (now - self.right_raise_start > self.hold_time and
                              now - self.last_cmd_time > self.debounce_time):
                            self.follow_enabled = True
                            self.cmd_pub.publish(Bool(True))
                            self.reason_pub.publish(String("START: right hand raised"))
                            self.last_cmd_time = now
                            gesture_text = "RIGHT HAND → START"
                    else:
                        self.right_raise_start = None

                    # ================= LEFT HAND → STOP =================
                    if left_arm_ok and lw_y < ls_y:
                        if self.left_raise_start is None:
                            self.left_raise_start = now
                        elif (now - self.left_raise_start > self.hold_time and
                              now - self.last_cmd_time > self.debounce_time):
                            self.follow_enabled = False
                            self.cmd_pub.publish(Bool(False))
                            self.reason_pub.publish(String("STOP: left hand raised"))
                            self.last_cmd_time = now
                            gesture_text = "LEFT HAND → STOP"
                    else:
                        self.left_raise_start = None

                else:
                    self.right_raise_start = None
                    self.left_raise_start = None

                # --------- Draw skeleton ---------
                self.mp_draw.draw_landmarks(
                    frame,
                    result.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS
                )
            else:
                # Detected pose but not the tracked person
                self.right_raise_start = None
                self.left_raise_start = None
                gesture_text = "WRONG PERSON"

        # NEW: Draw tracked person's bounding box
        if self.tracked_bbox is not None:
            x, y, w, h = self.tracked_bbox
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 255), 2)
            cv2.putText(frame, "LOCKED PERSON", (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)

        # --------- Overlay status ---------
        status_text = "FOLLOWING" if self.follow_enabled else "STOPPED"
        color = (0, 255, 0) if self.follow_enabled else (0, 0, 255)

        cv2.putText(frame, f"STATUS: {status_text}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, color, 2)

        cv2.putText(frame, f"GESTURE: {gesture_text}",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 0), 2)

        tracking_text = "TRACKING" if self.tracked_bbox else "NO LOCK"
        cv2.putText(frame, f"LOCK: {tracking_text}",
                    (10, 100), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

        self.debug_pub.publish(
            self.bridge.cv2_to_imgmsg(frame, "bgr8")
        )


# =====================================================
if __name__ == "__main__":
    try:
        GestureControlNode()
    except rospy.ROSInterruptException:
        pass