import tensorflow as tf

from tensorflow_ocr.dgx.TF_Yunet_OCR_v2_dgx.YuNet_n_detect import YuNetBackbone


@tf.keras.utils.register_keras_serializable(package="YuNet")
class YuNetNClassifier(tf.keras.Model):
    def __init__(self, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.backbone = YuNetBackbone()
        self.pool = tf.keras.layers.GlobalAveragePooling2D()
        self.classifier = tf.keras.layers.Dense(num_classes)

    def build(self, input_shape):
        self.call(tf.keras.Input(batch_shape=input_shape, dtype=self.compute_dtype), training=False)
        super().build(input_shape)

    def call(self, x, training=None):
        x = self.backbone(x, training=training)[-1]
        return self.classifier(self.pool(x))

    def get_config(self):
        return {**super().get_config(), "num_classes": self.num_classes}


def yunet_n_classifier(num_classes):
    return YuNetNClassifier(num_classes)
