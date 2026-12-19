import torch.nn as nn

from ocr_Yunet.ocr_Yunet_v1.YuNet_n_detect import YuNetBackbone


class YuNetNClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = YuNetBackbone()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.backbone(x)[-1]
        x = self.pool(x)
        x = x.flatten(1)
        return self.classifier(x)


def yunet_n_classifier(num_classes):
    return YuNetNClassifier(num_classes)
