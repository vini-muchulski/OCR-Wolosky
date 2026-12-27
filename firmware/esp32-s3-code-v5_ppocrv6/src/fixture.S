.section .rodata.ocr,"a",@progbits
.balign 16
.global ocr_model
ocr_model:
.incbin "data/recognizer.espdl"
.global ocr_model_bytes
ocr_model_bytes:
.long . - ocr_model

.balign 16
.global yunet_model
yunet_model:
.incbin "data/yunet_n_detector_int8.tflite"
.global yunet_model_bytes
yunet_model_bytes:
.long . - yunet_model

.global ocr_vocab
ocr_vocab:
.incbin "data/ctc.bin"
.if (. - ocr_vocab) != 6906 * 5
.error "Invalid CTC vocabulary size"
.endif

