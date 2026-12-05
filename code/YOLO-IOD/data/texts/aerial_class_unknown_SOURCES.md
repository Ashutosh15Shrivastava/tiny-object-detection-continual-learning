# Sources of `aerial_class_unknown.json` (improvement A4)

Object classes of aerial benchmarks, written as natural words for YOLO-World. Scene-level classes (airport, harbor, dam, golf course, stadium, train station, expressway areas) are left out.
Names that are synonyms of the CURRENT stage's AI-TOD classes are removed per stage by CPR (`AITOD_SYNONYMS` in `aitod/common.py`); names of future classes stay, as in YOLO-IOD's COCO vocabulary.

- **DOTA-v2.0 (Ding et al., TPAMI 2022)**: plane, ship, storage tank, baseball diamond, tennis court, basketball court, ground track field, bridge, large vehicle, small vehicle, helicopter, soccer ball field, swimming pool, container crane, helipad
- **xView (Lam et al., 2018)**: fixed-wing aircraft, small aircraft, cargo plane, helicopter, passenger vehicle, car, bus, pickup truck, utility truck, truck, cargo truck, truck tractor, trailer, crane truck, railway vehicle, passenger car, freight car, tank car, locomotive, maritime vessel, motorboat, sailboat, tugboat, barge, fishing boat, ferry, yacht, container ship, oil tanker, engineering vehicle, tower crane, container crane, mobile crane, dump truck, excavator, bulldozer, cement mixer, tent, shed, building, aircraft hangar, shipping container, pylon, tower, storage tank, helipad
- **DIOR (Li et al., ISPRS 2020)**: airplane, baseball field, basketball court, bridge, chimney, ground track field, overpass, ship, storage tank, tennis court, vehicle, windmill
- **FAIR1M (Sun et al., ISPRS 2022)**: airliner, small car, van, bus, cargo truck, dump truck, trailer, tractor, excavator, passenger ship, motorboat, fishing boat, tugboat, cargo ship, warship, baseball field, basketball court, football field, tennis court, bridge
- **common aerial objects**: wind turbine, solar panel, roof, tree, road, parking lot, boat, person, pedestrian, bicycle, motorcycle

Total distinct names: 82
