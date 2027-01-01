#!/bin/bash
# Downloads the public data sets that are available on GitHub into the working folder.   PLACE_DIR=/full/path/of/rebuilt bash download.sh
# paper/DATA.md lists all sources, and the two data sets that have to be prepared by hand.
set -e
C="$PLACE_DIR/.cache"
mkdir -p "$C/down" "$C/pub" "$C/real" "$C/fresh3" "$C/recordings"
# data sets with outcomes (Sections 5.1 and 5.3): Rdatasets, https://vincentarelbundock.github.io/Rdatasets
for f in CardioDataSets/mriCardioVars_tbl_df ISLR/Hitters MASS/Cars93 MedDataSets/bdims_tbl_df Stat2Data/RailsTrails agridat/hadasch.lettuce agridat/hadasch.lettuce.markers bayesrules/fake_news \
  bayesrules/spotify causaldata/nhefs_complete dslabs/tissue_gene_expression ggplot2/midwest modeldata/Chicago modeldata/ad_data modeldata/ames modeldata/attrition modeldata/cells modeldata/chem_proc_yield \
  modeldata/hepatic_injury_qsar modeldata/ischemic_stroke modeldata/leaf_id_flavia modeldata/meats modeldata/mlc_churn modeldata/pd_speech modeldata/permeability_qsar modeldata/scat modeldata/wa_churn mosaicData/HELPrct \
  openintro/email openintro/epa2021 openintro/evals psych/bfi sem/HS.data survival/pbc vcdExtra/ICU wooldridge/lawsch85 wooldridge/loanapp wooldridge/mlb1 wooldridge/nbasal wooldridge/sleep75 wooldridge/wage1; do
  curl -fsS -o "$C/down/${f/\//_}.csv" "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/$f.csv"
done
# further data sets with outcomes: Rdatasets
mkdir -p "$C/further_data"
for f in HistData/Guerry Ecdat/University folio/kommos cluster/votes.repub heplots/MockJury bayesrules/basketball fpp2/visnights agridat/vargas.wheat1.traits medicaldata/smartpill Ecdat/HC \
  fivethirtyeight/fandango archdata/Bornholm DAAG/bomregions2021 asaur/hepatoCellular KMsurv/bmt Ecdat/OCC1950 bayesrules/weather_australia medicaldata/blood_storage; do
  curl -fsS -o "$C/further_data/$(basename $f).csv" "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/$f.csv"
done
get() { [ -e "$C/$2" ] || git clone -q --depth 1 "https://github.com/$1" "$C/$2"; }
# data sets with known groups (Section 5.2)
get rongstat/meta-visualization pub/meta-visualization
get jundongl/scikit-feature real/scikit-feature
get zalandoresearch/fashion-mnist fresh3/fm
# recordings (Section 5.2)
get hfawaz/cd-diagram recordings/cd-diagram
get karolpiczak/ESC-50 recordings/ESC-50
get soerenab/AudioMNIST recordings/AudioMNIST
get mathworks/RollingElementBearingFaultDiagnosis-Data recordings/RollingElementBearingFaultDiagnosis-Data
get bregydoc/bcidatasetIV2a recordings/bcidatasetIV2a
