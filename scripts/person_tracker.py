#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
import time

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Int32, Int32MultiArray


def iou_xywh(a, b):
    """IoU for (x,y,w,h) boxes"""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b

    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)

    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih

    area_a = aw * ah
    area_b = bw * bh

    return inter / (area_a + area_b - inter + 1e-6)


class PersonTracker(object):

    def __init__(self):
        rospy.init_node("person_tracker")
        rospy.loginfo("YOLOv3 + CSRT (IoU identity lock)")

        cv2.setNumThreads(6)
        cv2.setUseOptimized(True)

        self.bridge = CvBridge()

        # ---------------- PARAMETERS ----------------
        self.detect_interval = 1.0
        self.last_detect_time = 0.0

        self.iou_lock_thresh = 0.25
        self.lost_frames_to_unlock = 8

        # ---------------- STATE ----------------
        self.locked_box = None
        self.lost_count = 0

        # ---------------- YOLOv3 ----------------
        self.cfg = "/home/ashan/yolo/yolov3.cfg"
        self.weights = "/home/ashan/yolo/yolov3.weights"
        self.names = "/home/ashan/yolo/coco.names"

        self.net = cv2.dnn.readNetFromDarknet(self.cfg, self.weights)
        self.classes = open(self.names).read().strip().split("\n")
        self.out_layers = self.net.getUnconnectedOutLayersNames()

        # ---------------- TRACKER ----------------
        self.tracker = cv2.TrackerCSRT_create()
        self.tracking = False

        # ---------------- ROS ----------------
        self.center_pub = rospy.Publisher("/person/center_x", Int32, queue_size=1)
        self.bbox_pub = rospy.Publisher("/person/bbox", Int32MultiArray, queue_size=1)
        self.debug_pub = rospy.Publisher("/person/debug_image", Image, queue_size=1)

        rospy.Subscriber(
            "/camera/color/image_raw",
            Image,
            self.image_cb,
            queue_size=1,
            buff_size=2**24
        )

        rospy.loginfo("Person tracker ready")

    # =====================================================
    def detect_people(self, frame):
        H, W = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame, 1 / 255.0, (416, 416),
            swapRB=True, crop=False
        )
        self.net.setInput(blob)
        outputs = self.net.forward(self.out_layers)

        boxes = []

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

                x = cx - bw // 2
                y = cy - bh // 2

                boxes.append((x, y, bw, bh))

        return boxes

    # =====================================================
    def publish_bbox(self, box):
        msg = Int32MultiArray()
        msg.data = [int(v) for v in box] if box else []
        self.bbox_pub.publish(msg)

    # =====================================================
    def image_cb(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception:
            return

        now = time.time()

        # ---------- CSRT tracking ----------
        if self.tracking:
            ok, box = self.tracker.update(frame)
            if ok:
                self.locked_box = tuple(map(int, box))
                self.lost_count = 0
            else:
                self.lost_count += 1

        # ---------- YOLO refresh ----------
        if (now - self.last_detect_time) > self.detect_interval:
            detections = self.detect_people(frame)
            self.last_detect_time = now

            if self.locked_box is None:
                if detections:
                    self.locked_box = max(detections, key=lambda b: b[2]*b[3])
                    self.tracker = cv2.TrackerCSRT_create()
                    self.tracker.init(frame, self.locked_box)
                    self.tracking = True
            else:
                best_iou = 0.0
                best_box = None
                for b in detections:
                    v = iou_xywh(self.locked_box, b)
                    if v > best_iou:
                        best_iou = v
                        best_box = b

                if best_box is not None and best_iou >= self.iou_lock_thresh:
                    self.locked_box = best_box
                    self.tracker = cv2.TrackerCSRT_create()
                    self.tracker.init(frame, self.locked_box)
                    self.lost_count = 0

        # ---------- unlock ----------
        if self.lost_count >= self.lost_frames_to_unlock:
            self.locked_box = None
            self.tracking = False
            self.lost_count = 0

        # ---------- publish ----------
        if self.locked_box is not None:
            x, y, w, h = self.locked_box
            cx = x + w // 2
            self.center_pub.publish(Int32(cx))
            self.publish_bbox(self.locked_box)

            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, "LOCKED PERSON",
                        (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0,255,0), 2)
        else:
            self.center_pub.publish(Int32(-1))
            self.publish_bbox(None)

        self.debug_pub.publish(
            self.bridge.cv2_to_imgmsg(frame, "bgr8")
        )


# =====================================================
if __name__ == "__main__":
    try:
        PersonTracker()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
