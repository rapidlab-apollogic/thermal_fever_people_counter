<p float="left">
  <a href="https://rapidlab.io/" target="_blank"><img src="https://rapidlab.io/wp-content/uploads/2023/12/logo_rapidlab.svg" width="160" alt="Rapidlab logo"></a>
</p>

# 🛠 Thermal Fever People Detection

Real-time detection of elevated body temperature from a thermal camera, running on an NVIDIA Jetson Nano.

Faces are detected in thermal frames with a YOLOv5 model (TensorRT), tracked across frames with SORT,
and the temperature of each face is classified as **normal**, **elevated** or **fever** by a fuzzy-logic
model. The model doesn't use a fixed threshold. It compares each face against a rolling history of
recently seen faces of similar size (distance from the camera), so it adapts to ambient conditions.

> **Disclaimer:** This repository is part of a [Thermal People Counter](https://github.com/rapidlab-apollogic/thermal_people_counter) project.

## 🇪🇺 Funding

This software is a result of the R&D project *"Universal IoT device for counting people and monitoring body temperature
in public transport and buildings using Edge AI"* co-financed by
the European Union from the European Regional Development Fund, as part of a programme of the National Centre for Research
and Development (NCBR).

Raw measurement data from the sensor comparison study carried out in the project are openly available on the Polish open
data portal: [dane.gov.pl](https://dane.gov.pl/pl/dataset/4701,wykrywanie-osob-z-pomiarem-temperatury).

> Projekt współfinansowany ze środków Unii Europejskiej w ramach Europejskiego Funduszu Rozwoju Regionalnego,
> Program Operacyjny Inteligentny Rozwój 2014–2020. Tytuł projektu: „Uniwersalne urządzenie IoT zliczające osoby
> oraz monitorujące temperaturę ciała w środkach transportu publicznego i budynkach z wykorzystaniem Edge AI”.

## How it works

- The `thermal_expert` reads raw frames from an i3system Thermal Expert camera and writes them to the Redis key `te_frame` (16-bit image, temperature in Kelvin × 100).
- Main loop detects and tracks faces, crops the temperature map for each face and draws the results on a colour preview, which it publishes to the Redis channel `stream_fever`.
- The `face_manager` splits faces into `MODEL_RESOLUTION` buckets by face size, sends crops to the fuzzy model and decides whether a fever was detected.
- The fuzzy model model compares
  peak temperatures in the inner, middle and outer face regions with the history, measured in standard
  deviations.


## 🗂 Repository Structure

| Path | Contents |
|------|----------|
| `src/` | Python application |
| `src/config/config.py` | Paths, detector, tracker and fuzzy-model parameters |
| `models/` | Face model weights |
| `services/` | systemd unit files |
| `thermal_expert` | Camera grabber binary (aarch64) |

The `.engine` files are tied to the GPU, TensorRT version and JetPack they were built with. On different
hardware or software, rebuild them from the `.pt` weights with
[tensorrtx](https://github.com/wang-xinyu/tensorrtx/tree/master/yolov5).

## 🔧 Requirements
The project has been implemented to work on Jetson Nano which is suitable for CUDA optimized computation to perform 
models inference on GPU. The CUDA Toolkit installation process is not described here and need to be configured before 
the project installation and usage. Worth mentioning is also that OpenCV with Cuda support is not required here. 

Jetson Nano supports by default Python 3.6 and the software was run only with this version.

Beside NVIDIA Jetson Nano following installations are needed:
- Redis server running on `localhost`
- i3system Thermal Expert SDK (`libi3system_te_64.so.2`) installed in `/usr/local/lib`

## ➕ Run

1. Adjust the paths in `src/config/config.py` (`PLUGIN_LIBRARY`, `ENGINE_FILE_PATH`, log and archive
   locations).
2. Make sure the Redis hash `settings` contains the keys listed above.
3. Copy the `*.service` files to `/etc/systemd/system/`, change the paths in them to match your
   installation, then enable and start them:

   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now thermal_expert.service fever.service
   ```

To run the application manually instead, start `./thermal_expert`, then run `python3 main.py` from `src/`.

## License

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE).
Third-party components keep their own licenses, listed below.

## Third-party components

| Component | Location | License |
|-----------|----------|---------|
| [SORT](https://github.com/abewley/sort) by Alex Bewley | `src/tracking/` | GPL-3.0 (see `src/tracking/LICENSE`) |
| [YOLOv5](https://github.com/ultralytics/yolov5) by Ultralytics (base architecture and pretrained weights of the face models) | `models/*.pt`, `models/*.engine` | AGPL-3.0 |
| [tensorrtx](https://github.com/wang-xinyu/tensorrtx) (YOLO layer plugin, TensorRT wrapper) | `models/libmyplugins.so`, `src/detection/trt_wrapper.py` | MIT |
| [cpp_redis](https://github.com/cpp-redis/cpp_redis) / [tacopie](https://github.com/cylix/tacopie) (statically linked) | `thermal_expert` | MIT |
| [simpful](https://github.com/aresio/simpful) | Python dependency | LGPL-3.0 |
| i3system Thermal Expert SDK | runtime dependency of `thermal_expert`, **not included** | proprietary |
| NVIDIA TensorRT | runtime dependency, **not included** | proprietary |