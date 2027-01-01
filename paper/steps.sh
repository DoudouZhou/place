#!/bin/bash
# Commands for running the studies of the paper again.   PLACE_DIR=/full/path/of/rebuilt bash steps.sh STEP
# PLACE_DIR is a working folder that rebuild.py has created. WORKERS is the number of processes (default 2).
# Every step replaces the stored results in this folder. The step tables then computes the tables and draws the figures from the new results.
# The steps marked with (data) need the public data sets, which have to be downloaded first.
# The tables take the results with the suggested number of dimensions from the step suggest, so run it together with place, sd, or stable.
# Figure S4 has its own programs and instructions in ../figure_s4.
set -e
cd "$PLACE_DIR/.cache"
export NET="$PLACE_DIR/.cache/got/place.npz" PYTHONPATH="$PLACE_DIR/.cache/fig" MPLBACKEND=Agg OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
W=${WORKERS:-2}
case $1 in
  example)   # Figure 1
    ALL=1 python -I fig/example_groups.py rivals fig/ex_all_p100.npz 2 100 5
    python -I fig/example_groups.py place fig/ex_place.npz 2 100 "$NET" 5 ;;
  word)      # Figure S5
    python -I fig/word.py "$NET" fig/word.npz 600 500 ;;
  place)     # Section 4, Figure 2, Tables 2, S7, and S10: PLACE
    cd "$PLACE_DIR"
    python -I mechanisms.py place place $W M,H,C,F
    python -I further_settings.py place more $W G,K,N,P,S
    python -I pack.py place .cache/got/sf1.npz place_M.csv
    python -I pack.py place .cache/got/sf2.npz place_H.csv place_C.csv place_F.csv
    python -I pack.py place .cache/got/sf3.npz more_G.csv more_K.csv more_N.csv more_P.csv more_S.csv ;;
  rivals)    # the same data sets: the other methods with all settings
    cd "$PLACE_DIR"
    python -I mechanisms.py rivals rivals $W M,H,C,F
    python -I further_settings.py rivals .cache/got/res/more $W G,K,N,P,S
    python -I pack.py rivals .cache/got/compact.npz rivals_M.csv rivals_H.csv rivals_C.csv rivals_F.csv ;;
  twelve)    # Table S9: the twelve further methods
    python -I twelve_methods.py rmore M,H,C,X 0 1
    FOUR=1 python -I twelve_methods.py rmoreF4 F 0 1
    SET=graph python -I twelve_methods.py graph M,X 0 1
    SET=graph python -I twelve_methods.py graphHC H,C 0 1
    SET=graph FOUR=1 python -I twelve_methods.py graphF F 0 1
    for i in 0 1; do SET=local python -I twelve_methods.py local M,H,C,X $i 2; done
    SET=local FOUR=1 python -I twelve_methods.py localF F 0 1 ;;
  single)    # the last three mechanisms of Table 2, all methods
    cd "$PLACE_DIR"
    python -I single_features.py place .cache/single_features_place_100.csv $W 100
    python -I single_features.py place .cache/single_features_place_500.csv $W 500
    python -c "import pandas as pd; pd.concat([pd.read_csv(f'.cache/single_features_place_{p}.csv') for p in (100, 500)]).to_csv('.cache/single_features_place.csv', index=False)"
    for p in 100 500; do for m in rivals twelve; do python -I single_features.py $m .cache/single_features_${m}_$p.csv $W $p; done; done ;;
  suggest)   # number of dimensions, stab: (data)
    for w in more sd stab; do for i in 0 1; do python -I suggested_dimensions.py $w $i 2 suggest_${w}_$i.csv; done; done ;;
  sd)        # factors that affect only the standard deviations (not in the paper)
    cd "$PLACE_DIR"
    python standard_deviations.py rivals $W .cache/sd/rivals.csv
    python standard_deviations.py place $W .cache/sd/place_fin.csv "$NET" ;;
  input)     # principal components or all variables as the input (data)
    for i in 0 1; do python -I all_variables.py $i 2 allvars_$i.csv; done
    python -I real_all_variables.py U 0 1 realall_U.csv
    python -I real_all_variables.py R 0 1 realall_R.csv
    python meta_visualization_input.py
    python kernel_spectral_axes.py ;;
  errors)    # Figure S3 (data)
    mkdir -p stored
    for f in obserr_halves*.npz; do [ -e "$f" ] && mv "$f" stored/ || true; done
    for i in 0 1; do python -I errors_simulated.py $i 2 100 obserr_sim_$i.npz; done
    python -I errors_real.py halves
    python -I errors_real.py halvesU ;;
  real)      # Section 5 (data). The stored results are moved, because finished data sets are not repeated
    cd "$PLACE_DIR"
    [ -d .cache/real_data_stored ] || { mv .cache/real_data .cache/real_data_stored; mkdir .cache/real_data; }
    python real_data.py rivals $W R,Q,P,U
    python real_data.py place $W R,Q,P,U "$NET" fin ;;
  books)     # books without rare words (data), after the step real
    python books.py books.csv 100 75 50 40 30 20 10 5 3 ;;
  stable)    # Figure 3 and Table S11, 26 data sets (data)
    for m in p 100; do KEEP=1 python stability_real.py stable_$m.csv 0 1 $m; done ;;
  groups)    # Figure 4 (data)
    python -I fig/groups_methods.py fig/pub_rivals.npz
    python -I fig/groups_more_methods.py fig/pub_more.npz
    python -I fig/groups_methods.py fig/pub_place.npz "$NET" ;;
  known)     # Section 4.3: PCA of a function of each variable
    python -I known_feature.py known_feature.csv ;;
  further)   # Figure 3 and Table S11, 20 data sets (data)
    for i in 0 1; do python -I further_data_sets.py further_data_sets_$i.csv $i 2; done
    python -c "import pandas as pd; pd.concat([pd.read_csv(f'further_data_sets_{i}.csv') for i in (0, 1)]).to_csv('further_data_sets.csv', index=False)" ;;
  classes)   # Section 5.2: 54 classification data sets (data)
    for i in 0 1; do python -I classification_data_sets.py classification_data_sets_$i.csv $i 2; done
    python -c "import pandas as pd; pd.concat([pd.read_csv(f'classification_data_sets_{i}.csv') for i in (0, 1)]).to_csv('classification_data_sets.csv', index=False)" ;;
  analyses)  # Table 3: clustering, ordering, and tests (data)
    python -I subsequent_analyses.py clusters analyses_clusters_U.csv U
    python -I subsequent_analyses.py clusters analyses_clusters_R.csv R
    python -I subsequent_analyses.py order analyses_order.csv
    python -I subsequent_analyses.py tests analyses_tests.csv ;;
  efficiency) # Section 3.3
    python efficiency.py ;;
  time)      # Table S5 on one core. times_gpu.py and times_gpu_visualization.py need a graphics card
    python -I parts_and_times.py "$NET" got/final.json
    python large_n.py large_n.json
    python times.py ;;
  tables)    # tables, numbers in the text, and figures from the results in this folder
    python table_simulation.py 0 got/sf1.npz got/sf2.npz got/sf3.npz
    python table_real_data.py fin
    python table_example.py fig/ex_all_p100.npz fig/ex_place.npz
    python table_reported.py got/sf1.npz
    python table_standard_deviations.py sd/rivals.csv sd/place_fin.csv suggest_sd_0.csv suggest_sd_1.csv
    for t in stability data_sets analyses numbers errors twelve_methods books input; do python table_$t.py; done
    python draw_final.py all ;;
  *) echo "example, word, place, rivals, twelve, single, known, suggest, sd, input, errors, real, books, stable, groups, further, classes, analyses, efficiency, time, or tables" ;;
esac
