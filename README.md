# Applied Spectroscopy and Remote Sensing for Planetary Surface and Atmospheric Characterisation

A compact Python experiment in spectral retrieval. It builds a synthetic near-infrared (0.8 to 2.6 µm) reflectance spectrum of a planetary surface seen through an atmosphere, adds noise, and recovers surface mineral fractions and gas amounts together.

![Endmembers, gas transmission, retrieval fit and error versus SNR](53314aa0-8c86-4034-9692-7f7931648f32.png)

## What it does

- **Surface model:** linear mixture of olivine, pyroxene, clay and dust, built from simplified Gaussian absorption bands.
- **Atmosphere model:** Beer-Lambert absorption by CO₂, H₂O and CH₄ along a two-way path (airmass 2.2).
- **Retrieval:** bounded non-linear least squares fit, with 1σ uncertainties from the covariance matrix.
- **Noise study:** RMS retrieval error at SNR 20 to 320, using 30 noise realisations at each level.

## Run it

```bash
pip install numpy scipy matplotlib
python main.py
```

The script prints the retrieval results, saves `spectroscopy_results.png` and opens the plot.

## Results at SNR 100

Reduced chi-square: 0.94

| Component | True | Retrieved |
|---|---|---|
| Olivine | 0.300 | 0.299 ± 0.002 |
| Pyroxene | 0.250 | 0.251 ± 0.004 |
| Clay | 0.150 | 0.150 ± 0.001 |
| Dust | 0.300 | 0.299 ± 0.003 |
| CO₂ | 1.000 | 0.996 ± 0.004 |
| H₂O | 0.300 | 0.299 ± 0.001 |
| CH₄ | 0.100 | 0.099 ± 0.001 |

Surface values are mixing fractions. Gas values are column amounts in arbitrary model units. Retrieval error falls steadily as SNR increases.

## Limitations

- All data are synthetic. Band shapes are illustrative, not taken from laboratory spectral libraries or line databases such as HITRAN.
- The same model generates and fits the data, so the accuracy shown is a best case and does not reflect performance on real observations.
- Surface mixing is linear. Intimate mixtures, scattering, thermal emission and instrument resolution are not modelled.
