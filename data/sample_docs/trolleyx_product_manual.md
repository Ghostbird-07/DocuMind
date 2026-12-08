# TrolleyX AMR - Product Manual

TrolleyX is the autonomous mobile robot (AMR) built by Quillfeather Robotics for moving shelves and
totes inside warehouses. This manual covers specifications, safety and maintenance.

## Specifications

The TrolleyX has a maximum payload of 180 kg and a top speed of 1.6 metres per second. When loaded
above 120 kg the speed is automatically limited to 1.0 metre per second. The robot weighs 74 kg and
measures 82 cm by 60 cm, with a height of 34 cm.

The battery is a 48 V lithium iron phosphate (LiFePO4) pack. A full charge gives about 9 hours of
continuous operation and takes 95 minutes on the standard dock. The robot returns to its dock
automatically when the battery drops below 18 percent.

## Navigation

TrolleyX localises using a combination of ceiling-facing camera markers and a 2D lidar. Localisation
accuracy is within 5 cm in mapped areas. Paths are planned with an A* planner on a 10 cm grid and
re-planned whenever an obstacle blocks the path for more than 3 seconds.

## Safety

Two emergency-stop buttons are mounted on opposite corners of the chassis. The front safety lidar
slows the robot when an object is within 1.5 metres and stops it completely within 0.4 metres.
TrolleyX is certified to ISO 3691-4 for driverless industrial trucks.

## Maintenance

The drive wheels must be inspected every 500 operating hours and replaced every 3,000 operating hours.
The lidar window should be wiped weekly with a dry microfibre cloth. Firmware updates are delivered
over Wi-Fi and are only installed while the robot is docked.

## Warranty

TrolleyX comes with a 24-month warranty covering the drive train, electronics and battery. The
warranty does not cover damage from operating above the rated payload.
