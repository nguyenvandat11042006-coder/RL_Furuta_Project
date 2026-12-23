# Let's inspect policy_weights.h by loading the weights in Python!
import re
import numpy as np
import torch
import torch.nn as nn

def parse_header(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    
    # Extract W1, B1, W2, B2, W3, B3
    def extract_floats(block):
        return [float(x.replace("f", "").strip()) for x in re.findall(r"[-+]?\d*\.\d+(?:e[-+]?\d+)?f?", block) if x]

    # regex for arrays
    w1_match = re.search(r"POLICY_W1\[16\]\[5\][^{]*\{([^;]+)\};", text)
    b1_match = re.search(r"POLICY_B1\[16\][^{]*\{([^;]+)\};", text)
    w2_match = re.search(r"POLICY_W2\[16\]\[16\][^{]*\{([^;]+)\};", text)
    b2_match = re.search(r"POLICY_B2\[16\][^{]*\{([^;]+)\};", text)
    w3_match = re.search(r"POLICY_W3\[1\]\[16\][^{]*\{([^;]+)\};", text)
    b3_match = re.search(r"POLICY_B3\[1\][^{]*\{([^;]+)\};", text)

    w1 = np.array(extract_floats(w1_match.group(1))).reshape(16, 5)
    b1 = np.array(extract_floats(b1_match.group(1)))
    w2 = np.array(extract_floats(w2_match.group(1))).reshape(16, 16)
    b2 = np.array(extract_floats(b2_match.group(1)))
    w3 = np.array(extract_floats(w3_match.group(1))).reshape(1, 16)
    b3 = np.array(extract_floats(b3_match.group(1)))

    print("Parsed weights from policy_weights.h successfully!")
    print(f"W1: {w1.shape}, B1: {b1.shape}, W2: {w2.shape}, B2: {b2.shape}, W3: {w3.shape}, B3: {b3.shape}")
    return w1, b1, w2, b2, w3, b3

if __name__ == "__main__":
    parse_header(r"C:\Users\Nnguyen Van Dat\Downloads\RLControl code-20261120T085422Z-1-001\RLControl code\policy_weights.h")
