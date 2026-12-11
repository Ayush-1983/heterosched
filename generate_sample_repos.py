"""
Builds 3 realistic student GitHub `.zip` project archives in `sample_repos/`
for live drag-and-drop & 1-click testing in `HeteroSched`:

  1. `sample_repos/opencv_invisibility_cloak.zip`
     Classic Indian student LinkedIn OpenCV HSV masking project (memory-bound).
  2. `sample_repos/action_recognition_opencv_cnn.zip`
     Multi-file OpenCV + PyTorch Conv2D/FFT Action Recognition project (includes
     a realistic `.item()` per-frame GPU sync-stall bug caught by our AST analyzer!).
  3. `sample_repos/gnn_traffic_predictor.zip`
     Irregular Graph PageRank + Sparse CSR SpMV + Attention MatMul hybrid repo.

Run: python3 generate_sample_repos.py
"""

import os
import zipfile

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "sample_repos")


REPOS = {
    "opencv_invisibility_cloak.zip": {
        "invisibility_cloak-main/README.md": "# Harry Potter Invisibility Cloak using OpenCV\nWebcam HSV color segmentation project.\n",
        "invisibility_cloak-main/cloak.py": '''import cv2
import numpy as np

def process_cloak_frame(frame, background):
    flipped = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(flipped, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, (0, 120, 70), (10, 255, 255))
    mask2 = cv2.inRange(hsv, (170, 120, 70), (180, 255, 255))
    mask = cv2.bitwise_or(mask1, mask2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    inv_mask = cv2.bitwise_not(mask)
    res1 = cv2.bitwise_and(background, background, mask=mask)
    res2 = cv2.bitwise_and(flipped, flipped, mask=inv_mask)
    final_frame = cv2.addWeighted(res1, 1.0, res2, 1.0, 0.0)
    active_px = cv2.countNonZero(mask)
    return final_frame, active_px
''',
    },
    "action_recognition_opencv_cnn.zip": {
        "human_action_recognition-main/preprocess.py": '''import cv2
import numpy as np

def preprocess_webcam_frame(raw_frame, prev_frame):
    resized = cv2.resize(raw_frame, (640, 480))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    motion = cv2.absdiff(resized, prev_frame)
    blob = cv2.dnn.blobFromImage(rgb)
    return blob, motion
''',
        "human_action_recognition-main/action_model.py": '''import torch
import torch.nn as nn
import torch.nn.functional as F

class ActionSpatioTemporalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(16, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.proj = nn.Linear(512, 512)

    def forward(self, x_tensor):
        h1 = F.relu(self.conv1(x_tensor))
        h2 = F.relu(self.conv2(h1))
        freq = torch.fft.rfft(h2)
        logits = self.proj(torch.flatten(h2, 1))
        pred = torch.argmax(logits, dim=1)
        return logits, pred, freq
''',
        "human_action_recognition-main/train_live.py": '''import torch
import torch.nn.functional as F

def run_training_epoch(model, batches, targets):
    total_loss = 0.0
    for x_batch, y_batch in zip(batches, targets):
        x_gpu = x_batch.to("cuda")
        logits, _, _ = model(x_gpu)
        loss = F.cross_entropy(logits, y_batch)
        loss.backward()
        # Student anti-pattern: forces synchronous PCIe GPU->Host stall every batch!
        total_loss += loss.item()
    return total_loss
''',
    },
    "gnn_traffic_predictor.zip": {
        "smart_traffic_gnn-main/graph_features.py": '''import numpy as np
import networkx as nx
from scipy.sparse import csr_matrix

def extract_road_network_centrality(adj_data, road_graph, flow_vec):
    centrality = nx.pagerank(road_graph)
    adj_csr = csr_matrix(adj_data)
    diffused = np.add(flow_vec, flow_vec)
    norm_val = np.linalg.norm(diffused)
    return centrality, adj_csr, norm_val
''',
        "smart_traffic_gnn-main/attention_head.py": '''import torch
import torch.nn as nn

def temporal_traffic_attention(node_embeds, qkv_weights):
    attn = nn.MultiheadAttention(768, 8)
    projected = node_embeds @ qkv_weights
    spectrum = torch.fft.rfft(projected)
    summary = torch.mean(projected)
    return projected, spectrum, summary
''',
    },
}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for zip_name, files_dict in REPOS.items():
        out_path = os.path.join(OUT_DIR, zip_name)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arc_path, content in files_dict.items():
                zf.writestr(arc_path, content)
        print(f"[generate_sample_repos] Created {out_path} ({len(files_dict)} files)")


if __name__ == "__main__":
    main()
