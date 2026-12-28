from ultralytics import YOLO
import torch
import matplotlib.pyplot as plt
import numpy as np
import cv2
import math
from tqdm import tqdm
import argparse
import time
import os

#os.chdir(r"G:\My Drive\Task_02\task_02")

class angle_orientation():
    """
    to find the left_signal and right_signal
    """
    def __init__(self,model_path):
      self.model = YOLO(model_path)
      self.right_signal , self.left_signal = list(), list()

    def preprosses(self,img, show_image=False):
        # Run model and get bounding boxes
        results = self.model(img, conf=0.1, iou = 0.5)
        bbox = results[0].boxes.data.int().cpu()

        if show_image:
            for r in results:
                im_array = r.plot()
            plt.imshow(im_array)
            plt.show()

        return bbox

    def bbox_iou(self,box1, box2):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        # Calculate area of intersection rectangle
        intersection_area = max((x2 - x1), 0) * max((y2 - y1), 0)

        # Calculate area of each bounding box
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

        # Calculate IoU
        iou = intersection_area / box2_area

        return iou

    def find_center(self,box):
        # Get the x-coordinate of the center of the box
        return box[0] + (box[2] - box[0]) / 2

    def overlapped_boxes(self, pred_pairs, image_width):
        # Remove overlapping pairs based on area ratio condition
        tough_ones = [pair for pair in pred_pairs 
                      if (pair[0][2] - pair[0][0]) * (pair[0][3] - pair[0][1]) / 
                        ((pair[1][2] - pair[1][0]) * (pair[1][3] - pair[1][1])) < 6]
        center_x = image_width / 2

        # Iterate over the tough_ones list and classify signals
        for pair in tough_ones:  # Use a slice to create a copy for iteration
            car, sig = pair
            if center_x < sig[2]:  # If signal is to the left of the center
                self.left_signal.append(sig)
                pred_pairs.remove(pair)  # Remove the pair from tough_ones 
            elif center_x > sig[2]:  # If signal is to the right of the center
                self.right_signal.append(sig)
                pred_pairs.remove(pair)  # Remove the pair from tough_ones
        
        return pred_pairs

    # def overlapped_boxes(self,pred_pairs):
    #     for i,bbox in enumerate(pred_pairs):
    #       ca_area = (bbox[0][2]-bbox[0][0])*(bbox[0][3]-bbox[0][1])
    #       signal_area = (bbox[1][2]-bbox[1][0])*(bbox[1][3]-bbox[1][1])
    #       print("ratio",ca_area/signal_area)
    #       if ca_area/signal_area < 6:
    #           del pred_pairs[i]
    #     return pred_pairs

    def split_and_assign(self, output,img_width,overlapped_boxes = True):
        # Separate predictions by class
        car_preds = [pred for pred in output if pred[-1] == 2]
        signal_preds = [pred for pred in output if pred[-1] == 0]
        bs_preds = [pred for pred in output if pred[-1] == 1]

        # Get potential pairs based on IoU threshold
        iou_matrix = torch.tensor([[self.bbox_iou(car[:4], signal[:4]) > 0.5 for car in car_preds] for signal in signal_preds])
        pred_pairs = [[car_preds[j],signal_preds[i]] for i, row in enumerate(iou_matrix) for j, match in enumerate(row) if match]
        if overlapped_boxes:
          pred_pairs = self.overlapped_boxes(pred_pairs,img_width)
        # Filter out undetected signals
        detected_signal = [pair[1].tolist() for pair in pred_pairs] if len(pred_pairs) > 0 else []
        undet_signal = [sig for sig in signal_preds if sig.tolist() not in detected_signal]

        #eft_signal, right_signal = [], []
        for car, sig in pred_pairs:
            center_x = self.find_center(car[:4])
            if center_x < img_width / 2:
                if center_x < sig[2]:
                    self.right_signal.append(sig.tolist())
                elif center_x > sig[0]:
                    self.left_signal.append(sig.tolist())
            else:
                if center_x > sig[0]:
                    self.left_signal.append(sig.tolist())
                elif center_x < sig[2]:
                    self.right_signal.append(sig.tolist())

        return  self.left_signal, self.right_signal, bs_preds, undet_signal
      
    def process_video(self, video_path, output_path):
        count = 0
        cap = cv2.VideoCapture(video_path)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = None
        start = time.time()
        while cap.isOpened():

            ret, frame = cap.read()
            if not ret:
                break
            count += 1
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            bbox = self.preprosses(frame_rgb)
            left_signal, right_signal, bs_signal, undet_signal = self.split_and_assign(bbox, frame.shape[1],overlapped_boxes=False)
            frame_rgb = self.visualize(frame_rgb, left_signal, right_signal, bs_signal, undet_signal)
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            self.left_signal, self.right_signal = [],[]

            if out is None:
                out = cv2.VideoWriter(output_path, fourcc, cap.get(cv2.CAP_PROP_FPS), (frame.shape[1], frame.shape[0]))

            out.write(frame_bgr)
        end = time.time()
        elapsed_time = end-start
        fps = count / elapsed_time if elapsed_time > 0 else 0
        print(f"The FPS of the model is {fps:.2f}")
        cap.release()
        out.release()

    def visualize(self,img,left_signal, right_signal, bs_pred, undet_signal,output_image_path = "test.jpg", img_show=False, save_frame = False):
        # Function for drawing a single box
        def draw_box(img, box, label, color, label_color, line_thickness=2, font_scale=1):
            x1, y1, x2, y2 = map(int, box[:4])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, line_thickness)
            cv2.putText(img, label, (x1, max(y1 - 10, 0)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, label_color, line_thickness, cv2.LINE_AA)

        # Draw all boxes with the assigned label and color
        if left_signal:
            for signal in left_signal:
                draw_box(img, signal, "LIS", (255, 64, 64), (255, 255, 64))

        if right_signal:
            for signal in right_signal:
                draw_box(img, signal, "RIS", (255, 64, 64), (0, 255, 255))

        if bs_pred:
            for signal in bs_pred:
                draw_box(img, signal, "BIS", (255, 64, 64), (0, 255, 255))

        if undet_signal:
            for signal in undet_signal:
                draw_box(img, signal, "Signal", (255, 64, 64), (255, 255, 64))

        # Convert color space and save the image
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if save_frame:
            cv2.imwrite(output_image_path, img_bgr)

        # Show image if specified
        if img_show:
            plt.imshow(img)
            plt.axis('off')
            plt.show()

        return img
    


def main():
    parser = argparse.ArgumentParser(description="Detect and annotate signals in an image or video.")
    parser.add_argument('--model_path', type=str,default="runs/detect/train5/weights/best.pt", help="Path to the YOLO model.")
    parser.add_argument('--image_path',type = str,help = "path to image")
    parser.add_argument('--video_path', type=str, help="Path to the input video file.")
    parser.add_argument('--output_image_path', type=str,default="output.jpg",help = "image_save_path")
    parser.add_argument('--output_path', type=str, default="output_video.mp4", help="Path to save the output video.")

    args = parser.parse_args()
    test = angle_orientation(args.model_path)

    if args.image_path:
        image = cv2.cvtColor(cv2.imread(args.image_path),cv2.COLOR_BGR2RGB)
        bbox = test.preprosses(image,show_image=False)
        left_signal,right_signal,bs_signal,undet_signal = test.split_and_assign(bbox,image.shape[1],overlapped_boxes=True)
        test.visualize(image,left_signal,right_signal,bs_signal,undet_signal,output_image_path = args.output_image_path,save_frame=True)

    elif args.video_path:
        # Process a video
        test.process_video(args.video_path, args.output_path)
        print(f"Video processed and saved as {args.output_path}.")
        
    else:
        print("Please provide either an --image_path or --video_path argument.")

if __name__ == "__main__":
    main()
