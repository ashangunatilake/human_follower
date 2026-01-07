#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import time

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Int32
from geometry_msgs.msg import Point  # NEW: for bounding box center
from std_msgs.msg import Int32MultiArray  # NEW: for bounding box


class PersonTracker(object):

    def __init__(self):
        rospy.init_node("person_tracker")

        rospy.loginfo("Starting YOLO + CSRT Person Tracker (Identity-Safe, Drop-in)")

        cv2.setNumThreads(6)
        cv2.setUseOptimized(True)

        self.bridge = CvBridge()

        # ---------------- PARAMETERS ----------------
        self.detect_interval = 2.0
        self.last_detect_time = 0.0

        # ---------------- IDENTITY LOCK ----------------
        self.locked_signature = None
        self.is_locked = False
        self.lock_threshold = 0.5

        # ---------------- YOLO SETUP (MATCH SECOND CODE) ----------------
        self.cfg = "/home/ashan/yolo/yolov3.cfg"
        self.weights = "/home/ashan/yolo/yolov3.weights"
        self.names = "/home/ashan/yolo/coco.names"

        self.net = cv2.dnn.readNetFromDarknet(self.cfg, self.weights)
        self.classes = open(self.names).read().strip().split("\n")

        # ---------------- TRACKER ----------------
        self.tracker = None
        self.tracking = False
        self.current_box = None  # NEW: store current tracking box

        # ---------------- ROS I/O (UPDATED) ----------------
        self.center_pub = rospy.Publisher("/person/center_x", Int32, queue_size=1)
        self.debug_pub = rospy.Publisher("/person/debug_image", Image, queue_size=1)
        
        # NEW: Publish bounding box for gesture controller
        self.bbox_pub = rospy.Publisher("/person/bbox", Int32MultiArray, queue_size=1)

        rospy.Subscriber(
            "/camera/color/image_raw",
            Image,
            self.image_cb,
            queue_size=1,
            buff_size=2**24
        )

        rospy.loginfo("Person tracker ready (drop-in compatible)")

    # =========================================================
    def extract_signature(self, frame, box):
        x, y, w, h = box
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)

        if w <= 0 or h <= 0:
            return None

        roi = frame[y:y+h, x:x+w]
        if roi.size == 0:
            return None

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        hist_h = cv2.calcHist([hsv], [0], None, [50], [0, 180])
        hist_s = cv2.calcHist([hsv], [1], None, [60], [0, 256])

        cv2.normalize(hist_h, hist_h, 0, 1, cv2.NORM_MINMAX)
        cv2.normalize(hist_s, hist_s, 0, 1, cv2.NORM_MINMAX)

        return np.concatenate([hist_h.flatten(), hist_s.flatten()])

    # =========================================================
    def compare_signature(self, a, b):
        if a is None or b is None:
            return 0.0

        return max(
            0.0,
            cv2.compareHist(
                a.reshape(-1, 1).astype(np.float32),
                b.reshape(-1, 1).astype(np.float32),
                cv2.HISTCMP_CORREL
            )
        )

    # =========================================================
    def detect_person(self, frame):
        (H, W) = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416), swapRB=True)
        self.net.setInput(blob)
        outputs = self.net.forward(self.net.getUnconnectedOutLayersNames())

        detections = []

        for out in outputs:
            for det in out:
                scores = det[5:]
                cid = np.argmax(scores)
                conf = scores[cid] * det[4]

                if self.classes[cid] != "person" or conf < 0.5:
                    continue

                cx = int(det[0] * W)
                cy = int(det[1] * H)
                bw = int(det[2] * W)
                bh = int(det[3] * H)

                box = (cx - bw // 2, cy - bh // 2, bw, bh)
                detections.append((box, conf))

        if not detections:
            return None

        # ---------- INITIAL LOCK ----------
        if not self.is_locked:
            box, _ = max(detections, key=lambda x: x[1])
            sig = self.extract_signature(frame, box)
            if sig is not None:
                self.locked_signature = sig
                self.is_locked = True
            return box

        # ---------- IDENTITY MATCH ----------
        best_box = None
        best_score = 0.0

        for box, conf in detections:
            sig = self.extract_signature(frame, box)
            sim = self.compare_signature(self.locked_signature, sig)
            score = (conf + sim) / 2.0

            if sim > self.lock_threshold and score > best_score:
                best_score = score
                best_box = box

        return best_box

    # =========================================================
    def publish_bbox(self, box):
        """NEW: Publish bounding box as [x, y, w, h]"""
        if box is not None:
            msg = Int32MultiArray()
            msg.data = [int(v) for v in box]
            self.bbox_pub.publish(msg)
        else:
            # Publish empty array when no tracking
            msg = Int32MultiArray()
            msg.data = []
            self.bbox_pub.publish(msg)

    # =========================================================
    def image_cb(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            return

        now = time.time()

        # ---------------- TRACK ----------------
        if self.tracking:
            ok, box = self.tracker.update(frame)

            if ok:
                x, y, w, h = map(int, box)
                self.current_box = (x, y, w, h)  # NEW: store box
                cx = x + w // 2
                self.center_pub.publish(Int32(cx))
                self.publish_bbox(self.current_box)  # NEW: publish bbox
                cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            else:
                self.tracking = False
                self.current_box = None  # NEW: clear box
                self.center_pub.publish(Int32(-1))
                self.publish_bbox(None)  # NEW: publish empty

        # ---------------- YOLO ----------------
        if (not self.tracking) or (now - self.last_detect_time > self.detect_interval):
            box = self.detect_person(frame)

            if box is not None:
                self.tracker = cv2.TrackerCSRT_create()
                self.tracker.init(frame, box)
                self.tracking = True
                self.current_box = box  # NEW: store box
                self.last_detect_time = now
                self.publish_bbox(box)  # NEW: publish bbox
            elif not self.tracking:
                self.publish_bbox(None)  # NEW: publish empty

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