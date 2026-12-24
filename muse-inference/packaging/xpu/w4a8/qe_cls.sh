#!/bin/bash
cd /data/xe2work
LAB=code0,code1,code2,code3,code4,code5,json0,json1,json2,json3,math0,math1,math2,math3,prose0,prose1,prose2,prose3,prose4,prose5
run(){ name=$1; shift; r3/qe.sh $name "$@" >> r3/qe_cls.log 2>&1; python3 -I /home/shi3z/xemuseglimmer/muse-inference/packaging/xpu/qe_compare.py r3/qe/base.bin r3/qe/$name.bin $LAB | python3 -I -c "import sys,json; d=json.loads(sys.stdin.read()); d['name']='$name'; print(json.dumps(d))" >> r3/qe_cls.jsonl; rm -f r3/qe/$name.bin; }
rm -f r3/qe_cls.jsonl
for sh in 6656x256 6656x4096 4096x6656 6656x19968 19968x6656; do
  run cls_${sh}_g64 GGML_SYCL_FAKEQ_W=g64_asym GGML_SYCL_FAKEQ_SHAPES=$sh
  run cls_${sh}_row GGML_SYCL_FAKEQ_W=row_asym GGML_SYCL_FAKEQ_SHAPES=$sh
done
echo QE_CLS_DONE >> r3/qe_cls.log
