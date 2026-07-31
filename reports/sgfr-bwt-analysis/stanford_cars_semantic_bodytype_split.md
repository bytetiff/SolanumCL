# Stanford Cars semantic body-type split draft

Purpose: draft a realistic semantic Class-IL split for Stanford Cars where each
task is a coherent vehicle segment rather than a mechanical `14 x 14` class
slice.

This is a markup artifact only. It does not change loaders or training code.

## Scenario

A vehicle recognition system is expanded by market segment. At each incremental
step a new body-style segment is added, and at inference time the model must
classify among all previously seen and newly added car classes without task id.

## Task groups

### task_00_sedan

- Acura RL Sedan 2012
- Acura TL Sedan 2012
- Acura TL Type-S 2008
- Acura TSX Sedan 2012
- Audi 100 Sedan 1994
- Audi S4 Sedan 2007
- Audi S4 Sedan 2012
- Audi S6 Sedan 2011
- Audi V8 Sedan 1994
- Bentley Arnage Sedan 2009
- Bentley Continental Flying Spur Sedan 2007
- Bentley Mulsanne Sedan 2011
- BMW 3 Series Sedan 2012
- BMW ActiveHybrid 5 Sedan 2012
- BMW M5 Sedan 2010
- Buick Regal GS 2012
- Buick Verano Sedan 2012
- Cadillac CTS-V Sedan 2012
- Chevrolet Cobalt SS 2010
- Chevrolet Impala Sedan 2007
- Chevrolet Malibu Hybrid Sedan 2010
- Chevrolet Malibu Sedan 2007
- Chevrolet Sonic Sedan 2012
- Chrysler 300 SRT-8 2010
- Dodge Charger Sedan 2012
- Dodge Charger SRT-8 2009
- Fisker Karma Sedan 2012
- Ford Fiesta Sedan 2012
- Ford Focus Sedan 2007
- Honda Accord Sedan 2012
- Hyundai Accent Sedan 2012
- Hyundai Azera Sedan 2012
- Hyundai Elantra Sedan 2007
- Hyundai Genesis Sedan 2012
- Hyundai Sonata Hybrid Sedan 2012
- Hyundai Sonata Sedan 2012
- Lincoln Town Car Sedan 2011
- Mercedes-Benz C-Class Sedan 2012
- Mercedes-Benz E-Class Sedan 2012
- Mercedes-Benz S-Class Sedan 2012
- Mitsubishi Lancer Sedan 2012
- Porsche Panamera Sedan 2012
- Rolls-Royce Ghost Sedan 2012
- Rolls-Royce Phantom Sedan 2012
- Suzuki Aerio Sedan 2007
- Suzuki Kizashi Sedan 2012
- Suzuki SX4 Sedan 2012
- Tesla Model S Sedan 2012
- Toyota Camry Sedan 2012
- Toyota Corolla Sedan 2012
- Volvo 240 Sedan 1993

Count: 51.

### task_01_suv_crossover

- Acura ZDX Hatchback 2012
- AM General Hummer SUV 2000
- BMW X3 SUV 2012
- BMW X5 SUV 2007
- BMW X6 SUV 2012
- Buick Enclave SUV 2012
- Buick Rainier SUV 2007
- Cadillac SRX SUV 2012
- Chevrolet Tahoe Hybrid SUV 2012
- Chevrolet TrailBlazer SS 2009
- Chevrolet Traverse SUV 2012
- Chrysler Aspen SUV 2009
- Dodge Durango SUV 2007
- Dodge Durango SUV 2012
- Dodge Journey SUV 2012
- Ford Edge SUV 2012
- Ford Expedition EL SUV 2009
- GMC Acadia SUV 2012
- GMC Terrain SUV 2012
- GMC Yukon Hybrid SUV 2012
- Hyundai Santa Fe SUV 2012
- Hyundai Tucson SUV 2012
- Hyundai Veracruz SUV 2012
- Infiniti QX56 SUV 2011
- Isuzu Ascender SUV 2008
- Jeep Compass SUV 2012
- Jeep Grand Cherokee SUV 2012
- Jeep Liberty SUV 2012
- Jeep Patriot SUV 2012
- Jeep Wrangler SUV 2012
- Land Rover LR2 SUV 2012
- Land Rover Range Rover SUV 2012
- Mazda Tribute SUV 2011
- Toyota 4Runner SUV 2012
- Toyota Sequoia SUV 2012
- Volvo XC90 SUV 2007

Count: 36.

### task_02_coupe_gt_sports

- Acura Integra Type R 2001
- Aston Martin V8 Vantage Coupe 2012
- Aston Martin Virage Coupe 2012
- Audi A5 Coupe 2012
- Audi R8 Coupe 2012
- Audi S5 Coupe 2012
- Audi TT RS Coupe 2012
- Audi TTS Coupe 2012
- Bentley Continental GT Coupe 2007
- Bentley Continental GT Coupe 2012
- BMW 1 Series Coupe 2012
- BMW M3 Coupe 2012
- Bugatti Veyron 16.4 Coupe 2009
- Chevrolet Corvette Ron Fellows Edition Z06 2007
- Chevrolet Corvette ZR1 2012
- Chevrolet Monte Carlo Coupe 2007
- Dodge Challenger SRT8 2011
- Ferrari 458 Italia Coupe 2012
- Ferrari FF Coupe 2012
- Ford GT Coupe 2006
- Honda Accord Coupe 2012
- Infiniti G Coupe IPL 2012
- Jaguar XK XKR 2012
- Lamborghini Aventador Coupe 2012
- Lamborghini Diablo Coupe 2001
- Lamborghini Gallardo LP 570-4 Superleggera 2012
- Lamborghini Reventon Coupe 2008
- McLaren MP4-12C Coupe 2012
- Mercedes-Benz SL-Class Coupe 2009
- Nissan 240SX Coupe 1998
- Plymouth Neon Coupe 1999
- Spyker C8 Coupe 2009

Count: 32.

### task_03_convertible_roadster

- Aston Martin V8 Vantage Convertible 2012
- Aston Martin Virage Convertible 2012
- Audi RS 4 Convertible 2008
- Audi S5 Convertible 2012
- Bentley Continental Supersports Conv. Convertible 2012
- BMW 1 Series Convertible 2012
- BMW 6 Series Convertible 2007
- BMW M6 Convertible 2010
- BMW Z4 Convertible 2012
- Bugatti Veyron 16.4 Convertible 2009
- Chevrolet Camaro Convertible 2012
- Chevrolet Corvette Convertible 2012
- Chrysler Crossfire Convertible 2008
- Chrysler PT Cruiser Convertible 2008
- Chrysler Sebring Convertible 2010
- Ferrari 458 Italia Convertible 2012
- Ferrari California Convertible 2012
- FIAT 500 Convertible 2012
- Ford Mustang Convertible 2007
- Geo Metro Convertible 1993
- Maybach Landaulet Convertible 2012
- Mercedes-Benz 300-Class Convertible 1993
- MINI Cooper Roadster Convertible 2012
- Rolls-Royce Phantom Drophead Coupe Convertible 2012
- smart fortwo Convertible 2012
- Spyker C8 Convertible 2009

Count: 26.

### task_04_hatchback_compact

- Audi TT Hatchback 2011
- Eagle Talon Hatchback 1998
- FIAT 500 Abarth 2012
- Hyundai Elantra Touring Hatchback 2012
- Hyundai Veloster Hatchback 2012
- Nissan Juke Hatchback 2012
- Nissan Leaf Hatchback 2012
- Scion xD Hatchback 2012
- Suzuki SX4 Hatchback 2012
- Volkswagen Beetle Hatchback 2012
- Volkswagen Golf Hatchback 1991
- Volkswagen Golf Hatchback 2012
- Volvo C30 Hatchback 2012

Count: 13.

### task_05_wagon

- Audi 100 Wagon 1994
- BMW 3 Series Wagon 2012
- Chevrolet HHR SS 2010
- Daewoo Nubira Wagon 2002
- Dodge Caliber Wagon 2007
- Dodge Caliber Wagon 2012
- Dodge Magnum Wagon 2008

Count: 7.

### task_06_pickup_cab

- Cadillac Escalade EXT Crew Cab 2007
- Chevrolet Avalanche Crew Cab 2012
- Chevrolet Silverado 1500 Classic Extended Cab 2007
- Chevrolet Silverado 1500 Extended Cab 2012
- Chevrolet Silverado 1500 Hybrid Crew Cab 2012
- Chevrolet Silverado 1500 Regular Cab 2012
- Chevrolet Silverado 2500HD Regular Cab 2012
- Dodge Dakota Club Cab 2007
- Dodge Dakota Crew Cab 2010
- Dodge Ram Pickup 3500 Crew Cab 2010
- Dodge Ram Pickup 3500 Quad Cab 2009
- Ford F-150 Regular Cab 2007
- Ford F-150 Regular Cab 2012
- Ford F-450 Super Duty Crew Cab 2012
- Ford Ranger SuperCab 2011
- GMC Canyon Extended Cab 2012
- HUMMER H2 SUT Crew Cab 2009
- HUMMER H3T Crew Cab 2010

Count: 18.

### task_07_van_minivan

- Chevrolet Express Cargo Van 2007
- Chevrolet Express Van 2007
- Chrysler Town and Country Minivan 2012
- Dodge Caravan Minivan 1997
- Dodge Sprinter Cargo Van 2009
- Ford E-Series Wagon Van 2012
- Ford Freestar Minivan 2007
- GMC Savana Van 2012
- Honda Odyssey Minivan 2007
- Honda Odyssey Minivan 2012
- Mercedes-Benz Sprinter Van 2012
- Nissan NV Passenger Van 2012
- Ram C_V Cargo Van Minivan 2012

Count: 13.

## Coverage

Total classes assigned: 196.

## Ambiguous decisions checked externally

- Buick Regal GS 2012 -> sedan.
- Chevrolet Cobalt SS 2010 -> sedan/coupe family; assigned to sedan because the
  dataset class lacks a coupe marker and 2010 Cobalt SS appears in both body
  styles in references.
- Chevrolet HHR SS 2010 -> wagon.
- FIAT 500 Abarth 2012 -> hatchback.
- Jaguar XK XKR 2012 -> coupe/GT. References describe XK/XKR as coupe or
  convertible; the dataset label lacks a convertible marker, so it is assigned
  to coupe/GT.
- Maybach Landaulet Convertible 2012 -> convertible.
- Porsche Panamera Sedan 2012 -> sedan, despite hatchback-style trunk.
- Ram C_V Cargo Van Minivan 2012 -> van/minivan.

Sources used for ambiguous classes:

- https://www.edmunds.com/chevrolet/hhr/2010/review/
- https://www.cars.com/articles/2010-chevrolet-cobalt-whats-new-1420685574548/
- https://www.netcarshow.com/buick/2012-regal_gs/
- https://www.edmunds.com/fiat/500/2012/review/
- https://www.edmunds.com/jaguar/xk/2012/review/
- https://www.cars.com/research/maybach-landaulet-2012/
- https://www.edmunds.com/porsche/panamera/2012/review/
- https://www.cars.com/articles/first-look-2012-ram-c-v-cargo-van-454075/

## Caveats

- This split is intentionally semantic and therefore imbalanced.
- It should be reported as an additional stress-test, not as the standard
  Stanford Cars Class-IL protocol.
- For paper tables, use macro task averages or macro class averages in addition
  to ordinary average accuracy, because task sizes range from 7 to 51 classes.
- A brand-grouped split should be stored separately, because it tests a
  different real-world scenario.
