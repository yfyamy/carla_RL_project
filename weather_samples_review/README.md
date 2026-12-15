# Weather samples for review

These are 26 CARLA front-camera stills at 640×384. Each weather preset shows the same two Town10HD_Opt views. The left view shows a bend behind a lead car. The right view shows a signalized intersection and a pedestrian. A clear daylight reference appears at the top of each comparison.

| Comparison | Sample IDs from milder to more challenging settings |
| --- | --- |
| [Night](comparisons/01_night.png) | `N1` dusk · `N2` streetlit night · `N3` headlights only |
| [Rain](comparisons/02_rain.png) | `R1` wet road after rain · `R2` light rain · `R3` moderate rain · `R4` heavy rain with haze |
| [Fog](comparisons/03_fog.png) | `F1` light · `F2` moderate · `F3` dense |
| [Night rain](comparisons/04_night_rain.png) | `NR1` light · `NR2` moderate |

The approved range for later collection is **C0, N1–N2, R1–R4, F1–F2, and NR1–NR2**. The reviewer marked **N3 (headlights only)** and **F3 (dense fog)** as too severe. The [approved weather manifest](approved_weather.json) records the settings for each preset. The two frames for each ID are in its own subfolder.

The preset names describe simulator settings. The images let you judge visibility in each setting. The stills share fixed camera poses so you can compare how well you can see the lane, lead car, pedestrian, and signals. The [capture manifest](samples.json) records camera poses and weather parameters.
