import os
import cv2
import torch
import argparse
from doclayout_yolo import YOLOv10
from pathlib import Path

"""  # 说明模型输出中各类别 ID 对应的语义标签（仅作为说明，不参与代码运行）
{
  0: 'title',
  1: 'plain text',
  2: 'abandon',
  3: 'figure',
  4: 'figure_caption',
  5: 'table',
  6: 'table_caption',
  7: 'table_footnote',
  8: 'isolate_formula',
  9: 'formula_caption',
}
"""


# 处理模型输出的布局结果，只保留“正文文本”的检测框
def process_layout(results):
    """
    从模型输出中提取正文文本框列表。

    返回值为列表，每个元素为 [x1, y1, x2, y2, conf]。
    """
    # YOLO 推理通常返回列表，这里只取第一张图片的结果
    result = results[0]
    # 用于存放筛选后的文本框信息
    text_list = []
    # 获取所有检测到的框（包含坐标、类别、置信度等）
    bboxes = result.boxes
    # 遍历每一个检测框
    for bbox in bboxes:
        # 获取左上角和右下角坐标 (x1, y1, x2, y2)
        xyxy = bbox.xyxy
        # 获取该检测框的置信度，并转为 Python 标量
        conf = bbox.conf.cpu().numpy()[0]
        # 获取该检测框的类别 ID
        class_id = int(bbox.cls)
        # 根据类别 ID 查到对应的类别名称字符串
        class_box = result.names[class_id]
        # 取出实际的坐标张量（去掉多余的维度）
        xyxy_box = xyxy[0]
        # 将检测框的关键信息整理成列表
        bbox_info = [
            int(xyxy_box[0]),  # 左上角 x 坐标
            int(xyxy_box[1]),  # 左上角 y 坐标
            int(xyxy_box[2]),  # 右下角 x 坐标
            int(xyxy_box[3]),  # 右下角 y 坐标
            conf,  # 置信度
        ]

        text_list.append(bbox_info)

        # # 只保留类别为“plain text”（正文文本）的框
        # if class_box == "plain text":
        #     # 将该文本框信息加入结果列表
        #     text_list.append(bbox_info)
        #     # 跳过后续逻辑（这里其实没有其他逻辑，仅表示当前循环结束）
        #     continue

    # 返回所有检测到的文本框信息
    return text_list


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="./model_path/doclayout_yolo_docstructbench_imgsz1024.pt",  # 默认模型权重文件路径
        required=False,
        type=str,
    )
    parser.add_argument("--image-path", default="./input", required=False, type=str)
    parser.add_argument(
        "--res-path",
        default="./output",
        required=False,
        type=str,
    )
    parser.add_argument("--imgsz", default=1024, type=int)
    parser.add_argument("--line-width", default=5, type=int)
    parser.add_argument("--font-size", default=20, type=int)
    parser.add_argument("--conf", default=0.2, type=float)
    args = parser.parse_args()

    # 自动选择推理设备：优先 GPU（CUDA），其次 MPS，最后 CPU
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    if not os.path.exists(args.res_path):
        os.makedirs(args.res_path)

    model = YOLOv10(args.model)
    for img_file in Path(args.image_path).rglob("*.jpg"):
        image = cv2.imread(str(img_file))
        det_res = model.predict(
            image,
            imgsz=args.imgsz,
            conf=args.conf,
            device=device,
        )

        annotated_frame = det_res[0].plot(
            pil=True, line_width=args.line_width, font_size=args.font_size
        )

        output_path = os.path.join(args.res_path, img_file.relative_to(args.image_path))
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, annotated_frame)
        print(f"Result saved to {output_path}")