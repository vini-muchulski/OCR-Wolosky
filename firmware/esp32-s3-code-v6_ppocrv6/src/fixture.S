.section .rodata.detector,"a",@progbits
.balign 16
.global detector_model
detector_model:
.incbin "data/detector.espdl"

.balign 16
.global ocr_model
ocr_model:
.incbin "recognizer.espdl"

.balign 16
.global ocr_vocab
ocr_vocab:
.incbin "ctc.bin"
.if (. - ocr_vocab) != 6906 * 5
.error "Invalid CTC vocabulary size"
.endif
