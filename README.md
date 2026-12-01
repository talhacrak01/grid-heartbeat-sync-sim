# 60-Second Grid Frequency Heartbeat & Synchronization Simulator (Devlog #12)

Teori veya kapalı kutu simülasyon yazılımları değil; doğrudan indirip kendi bilgisayarında çalıştırabileceğin açık kaynaklı **Python** elektrik şebekesi frekans ve senkronizasyon modeli. *Nature Energy* (`30 Ekim 2026 | DOI: 10.1038/s41560-026-02144-0`) çalışmasında 5 kıta ve 12 şebekede gözlemlenen 1 dakikalık (`1/60 Hz`) ortak saat senkronlu UPS/BESS darbesini Swing Denklemi, FFT harmonik analizi ve ölü bant duyarlılığıyla doğrular.

---

## Doğrulanan Mühendislik Bulguları

| Senaryo / Analiz | Temel Parametreler | Simülasyon Çıktısı | Resmî / Akademik Referans |
|---|---|---|---|
| **Kıta Avrupası `:00` Darbesi** | `S_base = 300 GW`, `H = 4,5 s`, `80.000 x 1 kW` | `79,69 MW` pik, **`2,99 mHz`** frekans çöküşü | *Nature Energy* (`~80 MW / ~3 mHz`), TEİAŞ–ENTSO-E 2015 LTA |
| **İrlanda Büyümesi (`2016 -> 2021`)** | `S_base = 5 GW`, `2 MW -> 7 MW` darbe | `3,44 -> 14,78 mHz` (**`4,30x`** artış) | İrlanda veri merkezi payı `~1/5`, `~4x` artış |
| **5 sn vs 60 sn Jitter (`sinc`)** | `Uniform(0, T)` pencere süpürmesi | `5 sn: -%1,15` vs `60 sn: -%96,50` (`-%99,91` harmonik güç) | `sinc(pi * T / 60)` analitik sönümlemesi |
| **Yıllık Regülatör Etkisi (`525.600 dk`)** | `SOGL Ek V` (`10 / 15 mHz`) & `sigma = 15 mHz` | CE: **`300.858 dk/yıl`** (`%57,2`), TEİAŞ PFK (`0 mHz`): **`%100`** | AB 2017/1485 Ek V, TEİAŞ Şebeke Yön. Md. 105 / Ek-17 |

---

## Simülasyon Grafikleri

### 1. Kıta Avrupası Senkron vs Jitter Darbesi & İrlanda `4,30x` Artışı
![Continental Europe vs Ireland Heartbeat](docs/ce_vs_ireland_heartbeat.png)

### 2. `Uniform(0, T)` Jitter Pencere Sönümlemesi & Yıllık Regülatör Hareketi
![Jitter Attenuation and Deadband Sensitivity](docs/jitter_sinc_and_deadband.png)

---

## Kurulum ve Çalıştırma

```bash
git clone https://github.com/talhacrak01/grid-heartbeat-sync-sim.git
cd grid-heartbeat-sync-sim
pip install -r requirements.txt
python -m grid_heartbeat_sim.simulate
```

---

### English Summary

Open-source Python Swing-Equation and FCR governor simulator modeling the 1-minute (`1/60 Hz`) grid frequency heartbeat documented across 5 continents and 12 power grids in *Nature Energy* (Oct 2026). Reproduces Continental Europe's `~80 MW / 2.99 mHz` synchronous UPS/BESS self-test pulse, Ireland's `4.30x` (`3.44 -> 14.78 mHz`) amplification from 2016 to 2021, `Uniform(0, 60s)` firmware jitter attenuation (`-96.50%` at `1/60 Hz` vs `-1.15%` for `5s`), and annual EU SOGL Annex V (`10 mHz` / `300,858 min/yr` at `sigma=15 mHz`) governor actuation impact.
