#!/bin/bash
cd /data/xe2work
LAB=code0,code1,code2,code3,code4,code5,json0,json1,json2,json3,math0,math1,math2,math3,prose0,prose1,prose2,prose3,prose4,prose5
run(){ name=$1; shift; r3/qe.sh $name "$@" >> r3/qe_all.log 2>&1; python3 -I /home/shi3z/xemuseglimmer/muse-inference/packaging/xpu/qe_compare.py r3/qe/base.bin r3/qe/$name.bin $LAB | python3 -I -c "import sys,json; d=json.loads(sys.stdin.read()); d['name']='$name'; print(json.dumps(d))" >> r3/qe_results.jsonl; rm -f r3/qe/$name.bin; }
rm -f r3/qe_results.jsonl
run act_token GGML_SYCL_FAKEQ_W=none GGML_SYCL_FAKEQ_A=token
run act_block GGML_SYCL_FAKEQ_W=none GGML_SYCL_FAKEQ_A=block
run row_sym GGML_SYCL_FAKEQ_W=row_sym
run row_asym GGML_SYCL_FAKEQ_W=row_asym
run g256_asym GGML_SYCL_FAKEQ_W=g256_asym
run g128_asym GGML_SYCL_FAKEQ_W=g128_asym
run g64_asym GGML_SYCL_FAKEQ_W=g64_asym
run g32_asym GGML_SYCL_FAKEQ_W=g32_asym
run g32_asym_act_block GGML_SYCL_FAKEQ_W=g32_asym GGML_SYCL_FAKEQ_A=block
run row_asym_act_token GGML_SYCL_FAKEQ_W=row_asym GGML_SYCL_FAKEQ_A=token
echo QE_ALL_DONE >> r3/qe_all.log
