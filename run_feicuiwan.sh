#!/usr/bin/env bash
# run_by_names.sh
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# ==== key ====
names=(
  "switzerland_seq4@8@sunny@500"
  "USA_seq5@8@sunset@300"
  "cloudy_400"
  "DJI_20250612194040_0013_V_900"
  "DJI_20250612173353_0002_V"
  "DJI_20250612174308_0001_V"
  "DJI_20250612182017_0001_V"
  "DJI_20250612182732_0001_V"
  "DJI_20250612183852_0005_V"
  "DJI_20250612193704_0010_V"
  "DJI_20250612193930_0012_V"
  "DJI_20250612194150_0014_V"
  "DJI_20250612194622_0018_V"
  "DJI_20250612194903_0021_V"
  "DJI_20250612173353_0002_V_test"
  "DJI_20250804192327_0002_V"
  "DJI_20241113180128_0042_D"
  "DJI_20250926152036_0002_V"
  "DJI_20250926152037_0002_V"
  "feicuiwan_sim_seq7"
  "test"
  "test_0018_V"
  "DJI_20250612194622_0018_V_1"
  "DJI_20251217153719_0002_V"
  "DJI_20251221132525_0004_V"
  "DJI_20251221132451_0003_V"
  "DJI_20251221132451_0003_V1"
  "DJI_20251221132451_0003_V2"
  "DJI_20251221132451_0003_V3"
  "DJI_20251221132259_0002_V"
  "DJI_20251221131951_0001_V_1"
  "DJI_20251221131951_0001_V"
  "DJI_20250612194622_0018_V"
  "DJI_20250612174308_0001_V"
  "DJI_20250612194622_0018_V"
  "DJI_20251119165945_0006_V"
  "DJI_20250612173353_0002_V"
  "0018_V"
  "DJI_20250612194622_0018_V"
  "DJI_20250612174308_0001_V"
  "DJI_20250612182017_0001_V"
  "DJI_20250612182732_0001_V"
  "DJI_20250612183852_0005_V"
  "DJI_20250612193930_0012_V"
  "DJI_20250612194150_0014_V"
  "DJI_20250612194903_0021_V"
  "2017_0001_V"
  "DJI_20250612174308_0001_V_1"
  "DJI_20250612182017_0001_V_1"
  "DJI_20250612193930_0012_V_1"
  "DJI_20251221132525_0004_V_1"
  "DJI_20250612194622_0018_V"
  "DJI_20250612174308_0001_V"
  "DJI_20250612182017_0001_V"
  "DJI_20250612182732_0001_V"
  "DJI_20250612183852_0005_V"
  "DJI_20250612193930_0012_V"
  "DJI_20250612194150_0014_V"
  "DJI_20250612194903_0021_V"
  "DJI_20250612182732_0001_V_test"
)


# ==== name ====
target_names=(
  "DJI_20250612182732_0001_V"
)

# ==== init_euler & init_trans ====
read_pose_from_file() {
  local name="$1"
  local pose_file="/media/amax/AE0E2AFD0E2ABE69/datasets/poses/${name}.txt"

  if [[ ! -f "$pose_file" ]]; then
    echo "❌ pose: $pose_file"
    return 1
  fi

  local first_line
  first_line=$(head -n 1 "$pose_file")

  # name lon lat alt roll pitch yaw
  read -r _ lon lat alt roll pitch yaw <<< "$first_line"

  init_euler="[$pitch, $roll, $yaw]"
  init_trans="[$lon, $lat, $alt]"

  echo "$init_euler|$init_trans"
  return 0
}  

# ==== target_names ====
for target_name in "${target_names[@]}"; do
  index=-1
  for i in "${!names[@]}"; do
    if [[ "${names[$i]}" == "$target_name" ]]; then
      index=$i
      break
    fi
  done

  if [[ $index -ge 0 ]]; then
    result=$(read_pose_from_file "$target_name")
    if [[ $? -ne 0 ]]; then
      echo "❌ $target_name pose file not found or error reading pose."
      continue
    fi

    IFS='|' read -r euler trans <<< "$result"

    echo "==== RUN $target_name ===="
    echo "euler : $euler"
    echo "trans : $trans"

    python "$script_dir/main.py" \
      --config "$script_dir/configs/feicuiwan_m4t.yaml" \
      --init_euler "$euler" \
      --init_trans "$trans" \
      --name "$target_name"

    echo -e "==== $target_name OVER ====\n"

  else
    echo "❌ name=$target_name not found in names array."
  fi
done
