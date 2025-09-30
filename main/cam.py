import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO11n-pose model
model = YOLO("model/yolo11n-pose.pt")

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    def is_valid_point(pt):
        return pt != (0, 0)    
    # Run YOLO pose inference
    results = model(frame, verbose=False)

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()   # [x1,y1,x2,y2]
        classes = r.boxes.cls.cpu().numpy()  # class IDs
        keypoints = r.keypoints.xy.cpu().numpy()  # (num_people,17,2)

        for i, box in enumerate(boxes):
            cls = int(classes[i])
            if cls == 0:  # person
                person_kpts = keypoints[i]

                # Get head & hands
                head = tuple(person_kpts[0].astype(int))
                left_hand = tuple(person_kpts[9].astype(int))
                right_hand = tuple(person_kpts[10].astype(int))
                left_elbow = tuple(person_kpts[7].astype(int))
                right_elbow = tuple(person_kpts[8].astype(int))
                left_shoulder = tuple(person_kpts[5].astype(int))
                right_shoulder = tuple(person_kpts[6].astype(int))
                
            

                # Draw bounding box
                x1, y1, x2, y2 = box.astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # # Draw keypoints
                # cv2.circle(frame, head, 5, (255, 0, 0), -1)       # head = blue
                # cv2.circle(frame, left_hand, 5, (0, 0, 255), -1)  # left hand = red
                # cv2.circle(frame, right_hand, 5, (0, 255, 255), -1)  # right hand = yellow
                # cv2.circle(frame, left_elbow, 5, (255, 255, 0), -1)  # left elbow = cyan
                # cv2.circle(frame, right_elbow, 5, (255, 0, 255), -1)  # right elbow = magenta
                # cv2.circle(frame, left_shoulder, 5, (128, 0, 128), -1)  # left shoulder = purple
                # cv2.circle(frame, right_shoulder, 5, (0, 128, 128), -1)  # right shoulder = teal
                if is_valid_point(head): 
                    cv2.circle(frame, head, 5, (255, 0, 0), -1)       # head = blue
                if is_valid_point(left_hand):
                    cv2.circle(frame, left_hand, 5, (0, 0, 255), -1)  # left hand = red
                if is_valid_point(right_hand):
                    cv2.circle(frame, right_hand, 5, (0, 255, 255), -1)  # right hand = yellow
                if is_valid_point(left_elbow):
                    cv2.circle(frame, left_elbow, 5, (255, 255, 0), -1)  # left elbow = cyan
                if is_valid_point(right_elbow):
                    cv2.circle(frame, right_elbow, 5, (255, 0, 255), -1)  # right elbow = magenta
                if is_valid_point(left_shoulder):
                    cv2.circle(frame, left_shoulder, 5, (128, 0, 128), -1)  # left shoulder = purple
                if is_valid_point(right_shoulder):
                    cv2.circle(frame, right_shoulder, 5, (0, 128, 128), -1)  # right shoulder = teal
                mid_shoulder = ((left_shoulder[0]+right_shoulder[0])//2, (left_shoulder[1]+right_shoulder[1])//2)
                if is_valid_point(left_shoulder) and is_valid_point(right_shoulder) and is_valid_point(head):
                    cv2.circle(frame, mid_shoulder, 5, (0, 255, 0), -1)  # mid shoulder = green

                #create lines between keypoints
                if is_valid_point(left_shoulder) and is_valid_point(right_shoulder):
                    cv2.line(frame, left_shoulder, right_shoulder, (255, 255, 255), 2)
                if is_valid_point(left_shoulder) and is_valid_point(left_elbow):
                    cv2.line(frame, left_shoulder, left_elbow, (255, 255, 255), 2)
                if is_valid_point(left_elbow) and is_valid_point(left_hand):
                    cv2.line(frame, left_elbow, left_hand, (255, 255, 255), 2)
                if is_valid_point(right_shoulder) and is_valid_point(right_elbow):
                    cv2.line(frame, right_shoulder, right_elbow, (255, 255, 255), 2)
                if is_valid_point(right_elbow) and is_valid_point(right_hand):
                    cv2.line(frame, right_elbow, right_hand, (255, 255, 255), 2)
                if is_valid_point(left_shoulder) and is_valid_point(right_shoulder) and is_valid_point(head):
                    cv2.line(frame, head, mid_shoulder, (255, 255, 255), 2)
                # Label
                cv2.putText(frame, "Person", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                print("Person detected with keypoints:", left_hand, right_hand, head,
                                                                                left_elbow, right_elbow,
                                                                                left_shoulder, right_shoulder)

    cv2.imshow("YOLO11 Pose Estimation", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()