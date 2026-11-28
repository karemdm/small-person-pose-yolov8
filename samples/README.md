# Samples

| File | Content |
|---|---|
| `shinjuku_10s.mp4` | 10 s of the scramble crossing in Shinjuku, Tokyo, at night, filmed from high above: about a hundred people crossing at once, most of them small (1920×1080, 30 FPS, no audio). |

## Source

- `shinjuku_10s.mp4`: Tokyo Shinjuku crossing live webcam on YouTube: https://www.youtube.com/watch?v=6dp-bvQ7RWo

The clip is cut from `shinjuku_3min.mp4` in the [directional-line-crossing-counter](https://github.com/karemdm/directional-line-crossing-counter) samples, from 70 s, while the pedestrian light is green.

```bash
ffmpeg -ss 70 -i shinjuku_3min.mp4 -t 10 -an -c:v libx264 -crf 18 shinjuku_10s.mp4
```
