# Public data sets

The data sets are not included in this repository. `real_data/download.sh` downloads those that are available on GitHub into the working folder `PLACE_DIR/.cache` (about 6 GB, most of it for the recordings). The programs in `real_data` read them from there.

| Data | Section | Source | Folder in `.cache` |
|---|---|---|---|
| Data sets with outcomes | 5.1, 5.3 | [Rdatasets](https://vincentarelbundock.github.io/Rdatasets), one file `package_dataset.csv` for each data set. `outcome_data.py` and `outcomes_development.py` list the data sets and the outcomes | `down` |
| Further data sets with outcomes | 5.1, 5.3 | [Rdatasets](https://vincentarelbundock.github.io/Rdatasets), files `NAME.csv`, and the sonar signals (`Sonar.csv`) and the sign language (`Libras.tsv.gz`) of the [Penn Machine Learning Benchmarks](https://github.com/EpistasisLab/pmlb). `further_data_sets.py` lists the data sets and the outcomes | `further_data` |
| 54 classification data sets | 5.2 | [Penn Machine Learning Benchmarks](https://github.com/EpistasisLab/pmlb), files `NAME.tsv.gz`, and the table of all data sets as `summary.tsv`. `classification_data_sets.py` selects the data sets | `pmlb` |
| Digits, books, cell cycle | 5.2 | [meta-visualization](https://github.com/rongstat/meta-visualization), folder `Data`: test images of MNIST, books of Sah and Fokoué (2019), and E-MTAB-2805 of Buettner et al. (2015) | `pub/meta-visualization` |
| Clothes | 5.2 | [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), test images | `fresh3/fm` |
| Objects, faces | 5.2 | [scikit-feature](https://github.com/jundongl/scikit-feature), files `COIL20.mat` and `ORL.mat` | `real/scikit-feature` |
| Stem cells | 5.2 | [GSE98664](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE98664) of Hayashi et al. (2018), 421 cells at five time points and 500 genes. This data set has to be prepared by hand and saved as a pickled pair of the matrix and the times | `pub/timecourse.pkl` |
| Engines | Supplement F.2 | FordA of the UCR archive, from [cd-diagram](https://github.com/hfawaz/cd-diagram) | `recordings/cd-diagram` |
| Bearings | Supplement F.2 | [Data of the Society for Machinery Failure Prevention Technology](https://github.com/mathworks/RollingElementBearingFaultDiagnosis-Data) | `recordings/RollingElementBearingFaultDiagnosis-Data` |
| Brain recordings | Supplement F.2 | Data set 2a of the BCI Competition IV, from [bcidatasetIV2a](https://github.com/bregydoc/bcidatasetIV2a) | `recordings/bcidatasetIV2a` |
| Speakers | Supplement F.2 | [AudioMNIST](https://github.com/soerenab/AudioMNIST), speakers 12, 31, 32, 47, 48, and 57 | `recordings/AudioMNIST` |
| Sounds | Supplement F.2 | [ESC-50](https://github.com/karolpiczak/ESC-50), the ten classes of ESC-10 | `recordings/ESC-50` |
