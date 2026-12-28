.section .rodata.indra,"a",@progbits
.balign 16
.global indra_model
indra_model:
.incbin "data/model.espdl"
.balign 16
.global indra_test
indra_test:
.incbin "data/test.bin"
.global indra_test_size
indra_test_size:
.long indra_test_size - indra_test
.balign 16
.global indra_rec
indra_rec:
.incbin "data/rec.espdl"
.balign 16
.global indra_extra
indra_extra:
.incbin "data/extra.bin"
.balign 4
.global indra_extra_size
indra_extra_size:
.long indra_extra_size - indra_extra
