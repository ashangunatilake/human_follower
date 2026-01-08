#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import time

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, Int32MultiArray


class PersonTracker(object):

    def __init__(self):
        rospy.init_node("person_tracker")

        rospy.loginfo("Starting YOLOv3 + CSRT Person Tracker")

        cv2.setNumThreads(6)
        cv2.setUseOptimized(True)

        self.bridge = CvBridge()

        # ---------------- PARAMETERS ----------------
        self.detect_interval = 2.0   # seconds
        self.last_detect_time = 0.0

        # ---------------- YOLO SETUP ----------------
        self.cfg = "/home/ashan/yolo/yolov3.cfg"
        self.weights = "/home/ashan/yolo/yolov3.weights"
        self.names = "/home/ashan/yolo/coco.names"

        self.net = cv2.dnn.readNetFromDarknet(self.cfg, self.weights)
        self.classes = open(self.names).read().strip().split("\n")

        # ---------------- TRACKER ----------------
        self.tracker = None
        self.tracking = False

        # ---------------- ROS I/O ----------------
        self.center_pub = rospy.Publisher(
            "/person/center_x", Int32, queue_size=1
        )

        self.bbox_pub = rospy.Publisher(
            "/person/bbox", Int32MultiArray, queue_size=1
        )

        self.debug_pub = rospy.Publisher(
            "/person/debug_image", Image, queue_size=1
        )

        rospy.Subscriber(
            "/camera/color/image_raw",
            Image,
            self.image_cb,
            queue_size=1,
            buff_size=2**24
        )

        rospy.loginfo("Person tracker node ready")

    # =========================================================
    def detect_person(self, frame):
        """Run YOLO once to initialize tracker"""
        (H, W) = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, (416, 416), swapRB=True
        )

        self.net.setInput(blob)
        outputs = self.net.forward(
            self.net.getUnconnectedOutLayersNames()
        )

        best_box = None
        best_conf = 0.0

        for output in outputs:
            for det in output:

                if np.any(np.isnan(det)):
                    continue

                objectness = det[4]
                scores = det[5:]
                class_id = np.argmax(scores)
                confidence = objectness * scores[class_id]

                if self.classes[class_id] != "person":
                    continue

                if confidence > 0.6 and confidence > best_conf:
                    cx = int(det[0] * W)
                    cy = int(det[1] * H)
                    bw = int(det[2] * W)
                    bh = int(det[3] * H)

                    x = int(cx - bw / 2)
                    y = int(cy - bh / 2)

                    best_box = (x, y, bw, bh)
                    best_conf = confidence

        return best_box

    # =========================================================
    def publish_bbox(self, box):
        """Publish bounding box as [x, y, w, h]"""
        msg = Int32MultiArray()
        if box is not None:
            msg.data = [int(v) for v in box]
        else:
            msg.data = []
        self.bbox_pub.publish(msg)

    # =========================================================
    def image_cb(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            return

        now = time.time()

        # ---------------- TRACKING ----------------
        if self.tracking:
            success, box = self.tracker.update(frame)

            if success:
                x, y, w, h = map(int, box)
                cx = x + w // 2

                self.center_pub.publish(Int32(cx))
                self.publish_bbox((x, y, w, h))

                cv2.rectangle(
                    frame, (x, y), (x + w, y + h),
                    (0, 255, 0), 2
                )
                cv2.putText(
                    frame, "TRACKING",
                    (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2
                )
            else:
                rospy.logwarn("Tracking lost")
                self.tracking = False
                self.center_pub.publish(Int32(-1))
                self.publish_bbox(None)

        # ---------------- YOLO RE-DETECTION ----------------
        if (not self.tracking) or (now - self.last_detect_time > self.detect_interval):

            box = self.detect_person(frame)

            if box is not None:
                rospy.loginfo("YOLO detected person — reinitializing tracker")

                self.tracker = cv2.TrackerCSRT_create()
                self.tracker.init(frame, box)

                self.tracking = True
                self.last_detect_time = now

                self.publish_bbox(box)
            elif not self.tracking:
                self.publish_bbox(None)

        # ---------------- DEBUG IMAGE ----------------
        self.debug_pub.publish(
            self.bridge.cv2_to_imgmsg(frame, "bgr8")
        )


# =========================================================
if __name__ == "__main__":
    try:
        PersonTracker()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
