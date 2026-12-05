#!/usr/bin/env bash
# BTP live demo, DGX side. Makes /home/ashutosh/BTP_live_pack.tgz with
# stand-alone copies of 9 trained detectors (student weights only, fp16),
# the CLIP text encoder and 24 sample images. NOTHING is trained.
# Run on the DGX OUTSIDE Slurm on ONE GPU with free memory (16 GB cap,
# like the smoke test; each model takes about 1-2 min):
#     cd /home/ashutosh/BTPYOLOAITODV2 && bash run/gpu_free.sh
#     export CUDA_VISIBLE_DEVICES=<one GPU id>
#     cd /home/ashutosh/BTPDEMO_live && nohup bash dgx_pack.sh > pack.log 2>&1 &
#     tail -f pack.log
# Read-only for every project. A finished model is skipped: if anything is
# killed, run the same command again.
set -u
cd "$(dirname "$0")"
[ -n "${CUDA_VISIBLE_DEVICES:-}" ] || { echo "Set CUDA_VISIBLE_DEVICES to ONE free GPU first (bash /home/ashutosh/BTPYOLOAITODV2/run/gpu_free.sh)"; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}"
PACK=/home/ashutosh/BTPDEMO_live/live_pack; mkdir -p $PACK/samples $PACK/_logs
V1=/home/ashutosh/BTPNEWYOLOTEST; V1PY=/home/ashutosh/venvs/BTP8NOVENV/bin/python; V1O=$V1/outputs/main; R1=$V1/YOLO-IOD
V2=/home/ashutosh/BTPYOLOAITODV2; V2PY=/home/ashutosh/venvs/BTPYOLOAITOD/bin/python; V2O=$V2/outputs; R2=$V2/YOLO-IOD
AIMG=/home/ashutosh/AITOD_dataset/val/images
DIMG=/home/ashutosh/DIOR_dataset/DIOR-VOC/VOC2007/JPEGImages
A2="airplane,bridge"; A4="$A2,storage tank,ship"; A6="$A4,swimming pool,vehicle"; A8="$A6,person,windmill"
D5="airplane,airport,bridge,expressway service area,expressway toll station"
T10="airplane,airport,bridge,expressway service area,expressway toll station,harbor,overpass,ship,train station,vehicle"
T20="$T10,baseball field,basketball court,chimney,dam,golf course,ground track field,stadium,storage tank,tennis court,windmill"
D20="$D5,baseball field,basketball court,golf course,chimney,dam,ground track field,stadium,storage tank,tennis court,windmill,harbor,overpass,ship,train station,vehicle"
ACHK="$AIMG/17336.png,$AIMG/16442.png"; DCHK="$DIMG/20279.jpg,$DIMG/11976.jpg"
FAIL=0
STAMP=$PACK/_stamp_$(date +%s); touch $STAMP   # files written by THIS run -> BTP_live_pack_add.tar
# name | label | dataset | python (original) | repo (original) | config | checkpoint | classes
pack() {
  local name=$1 label=$2 ds=$3 py=$4 repo=$5 cfg=$6 ckpt=$7 cls=$8 chk=$ACHK
  [ "$ds" = dior ] && chk=$DCHK
  [ -f $PACK/_check/${name}_PASS ] && { echo "skip $name (done, PASS)"; return; }
  [ -f "$ckpt" ] || { echo "MISSING $ckpt"; FAIL=1; return; }
  echo "== $name: reference run with the original model"
  for t in 1 2 3; do
    PYTHONPATH=$repo $py pack_models.py --mode ref --name $name --repo $repo --config $cfg --ckpt $ckpt \
      --classes "$cls" --images "$chk" --pack $PACK > $PACK/_logs/${name}_ref.log 2>&1 && break
    echo "   attempt $t failed:"; tail -3 $PACK/_logs/${name}_ref.log; [ $t = 3 ] && { FAIL=1; return; }; sleep 5
  done
  echo "== $name: stand-alone copy + check"
  for t in 1 2 3; do
    PYTHONPATH=$R2 $V2PY pack_models.py --mode deploy --name $name --label "$label" --dataset $ds --repo $R2 \
      --config $cfg --ckpt $ckpt --classes "$cls" --images "$chk" --pack $PACK > $PACK/_logs/${name}_deploy.log 2>&1 \
      && { grep '\[pack\]' $PACK/_logs/${name}_deploy.log | tail -1; return; }
    echo "   attempt $t failed:"; tail -3 $PACK/_logs/${name}_deploy.log
    grep -q -- '-> FAIL' $PACK/_logs/${name}_deploy.log && { FAIL=1; return; }; sleep 5
  done
  FAIL=1
}
F=$V2O/aitod2_FULL; C=$V2O/aitod2_FULL_C1; DB=$V2O/dior_5x4_baseline; DF=$V2O/dior_5x4_FULL
pack aitod44_yoloiod_s0 "AI-TOD 4+4 · YOLO-IOD · after stage 0 (4 classes)" aitod $V1PY $R1 $V1O/configs/c4_4/s0_base.py $V1O/work/c4_4/s0_base/epoch_20.pth "$A4"
pack aitod44_yoloiod_s1 "AI-TOD 4+4 · YOLO-IOD · after stage 1 (8 classes)" aitod $V1PY $R1 $V1O/configs/c4_4/s1_task.py $V1O/work/c4_4/s1_task/epoch_20.pth "$A8"
pack aitod44_full_s0    "AI-TOD 4+4 · FULL (ours) · after stage 0 (4 classes)" aitod $V2PY $R2 $F/configs/c4_4/s0_base.py $F/work/c4_4/s0_base/epoch_20.pth "$A4"
pack aitod44_full_s1    "AI-TOD 4+4 · FULL (ours) · after stage 1 (8 classes)" aitod $V2PY $R2 $F/configs/c4_4/s1_task.py $F/work/c4_4/s1_task/epoch_20.pth "$A8"
pack aitod44_fullc1_s1  "AI-TOD 4+4 · FULL + C1 replay · after stage 1" aitod $V2PY $R2 $C/configs/c4_4/s1_task.py $C/work/c4_4/s1_task/epoch_20.pth "$A8"
pack aitod_joint        "AI-TOD · joint training (all 8 at once, upper bound)" aitod $V1PY $R1 $V1O/configs/joint/joint.py $V1O/work/joint/joint/epoch_20.pth "$A8"
pack dior5x4_yoloiod_s0 "DIOR 5+5+5+5 · YOLO-IOD · after stage 0 (5 classes)" dior $V2PY $R2 $DB/configs/dior_5x4/s0_base.py $DB/work/dior_5x4/s0_base/epoch_20.pth "$D5"
pack dior5x4_yoloiod_s3 "DIOR 5+5+5+5 · YOLO-IOD · after stage 3 (20 classes)" dior $V2PY $R2 $DB/configs/dior_5x4/s3_task.py $DB/work/dior_5x4/s3_task/epoch_20.pth "$D20"
pack dior5x4_full_s3    "DIOR 5+5+5+5 · FULL (ours) · after stage 3 (20 classes)" dior $V2PY $R2 $DF/configs/dior_5x4/s3_task.py $DF/work/dior_5x4/s3_task/epoch_20.pth "$D20"
# --- added 5 Dec: AI-TOD 2+2+2+2, DIOR 10+10, DIOR joint
for s in 0 1 2 3; do
  k=$([ $s = 0 ] && echo s0_base || echo s${s}_task); cl=$A2; [ $s = 1 ] && cl=$A4; [ $s = 2 ] && cl=$A6; [ $s = 3 ] && cl=$A8
  n=$((2 * (s + 1)))
  pack aitod2222_yoloiod_s$s "AI-TOD 2+2+2+2 · YOLO-IOD · after stage $s ($n classes)" aitod $V1PY $R1 $V1O/configs/c2_2_2_2/$k.py $V1O/work/c2_2_2_2/$k/epoch_20.pth "$cl"
  pack aitod2222_full_s$s "AI-TOD 2+2+2+2 · FULL (ours) · after stage $s ($n classes)" aitod $V2PY $R2 $F/configs/c2_2_2_2/$k.py $F/work/c2_2_2_2/$k/epoch_20.pth "$cl"
done
pack aitod2222_fullc1_s3 "AI-TOD 2+2+2+2 · FULL + C1 replay · after stage 3" aitod $V2PY $R2 $C/configs/c2_2_2_2/s3_task.py $C/work/c2_2_2_2/s3_task/epoch_20.pth "$A8"
TB=$V2O/dior_10_10_baseline; TF=$V2O/dior_10_10_FULL; J=$V2O/dior_joint
pack dior1010_yoloiod_s0 "DIOR 10+10 · YOLO-IOD · after stage 0 (10 classes)" dior $V2PY $R2 $TB/configs/dior_10_10/s0_base.py $TB/work/dior_10_10/s0_base/epoch_20.pth "$T10"
pack dior1010_yoloiod_s1 "DIOR 10+10 · YOLO-IOD · after stage 1 (20 classes)" dior $V2PY $R2 $TB/configs/dior_10_10/s1_task.py $TB/work/dior_10_10/s1_task/epoch_20.pth "$T20"
pack dior1010_full_s0    "DIOR 10+10 · FULL (ours) · after stage 0 (10 classes)" dior $V2PY $R2 $TF/configs/dior_10_10/s0_base.py $TF/work/dior_10_10/s0_base/epoch_20.pth "$T10"
pack dior1010_full_s1    "DIOR 10+10 · FULL (ours) · after stage 1 (20 classes)" dior $V2PY $R2 $TF/configs/dior_10_10/s1_task.py $TF/work/dior_10_10/s1_task/epoch_20.pth "$T20"
pack dior_joint          "DIOR · joint training (all 20 at once, upper bound)" dior $V2PY $R2 $J/configs/dior_joint/joint.py $J/work/dior_joint/joint/epoch_20.pth "$D20"
# sample images for the demo (AI-TOD val, DIOR test; never used in training)
for f in 17336.png P2249__1.0__1200___4200.png 15146.png 02029.png 16442.png 21320.png P2680__1.0__600___600.png \
         9999945_00000_d_0000119__600_0.png 07418.png 2386__0_1800.png P1356__1.0__1800___3000.png 2564__2400_2475.png; do
  cp -n $AIMG/$f $PACK/samples/aitod_$f; done
for f in 17323.jpg 11976.jpg 22217.jpg 20279.jpg 13616.jpg 18083.jpg 19473.jpg 16860.jpg; do cp -n $DIMG/$f $PACK/samples/dior_$f; done
echo
ls $PACK/_check/*_PASS 2>/dev/null | wc -l | xargs echo "models PASS:"
if [ $FAIL = 0 ]; then
  tar cf /home/ashutosh/BTP_live_pack.tar -C /home/ashutosh/BTPDEMO_live --exclude='live_pack/_stamp_*' live_pack \
    && echo "ALL DONE -> /home/ashutosh/BTP_live_pack.tar ($(du -h /home/ashutosh/BTP_live_pack.tar | cut -f1), all models)"
  ( cd /home/ashutosh/BTPDEMO_live && find live_pack -type f -newer $STAMP ! -path '*/_*' > /tmp/btp_add_list.txt )
  if [ -s /tmp/btp_add_list.txt ]; then
    tar cf /home/ashutosh/BTP_live_pack_add.tar -C /home/ashutosh/BTPDEMO_live -T /tmp/btp_add_list.txt \
      && echo "NEW MODELS ONLY -> /home/ashutosh/BTP_live_pack_add.tar ($(du -h /home/ashutosh/BTP_live_pack_add.tar | cut -f1))"
  fi
else
  echo "Something failed (see above and $PACK/_logs/). Run the same command again; finished models are skipped."
fi
