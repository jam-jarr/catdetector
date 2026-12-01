# Notes for presentation/report

## Problems and Solutions

### Radar only output range and "detection state"

With only this data we can't do any signal processing or detect motion via phase shifts.

Solved this by putting the radar into debug mode, which allowed us to inspect raw doppler radar data.

With this we can do signal processing and run our own classifiers on labeled data.

### Getting good data is hard

Trying to control where a cat is is difficult, very difficult

We used treats and a can of tuna hit with a spoon to try to lure her over to the sensor and had someone else labeling the data in real time.

A python script listened for keystrokes in a TTY and send data to the firmware on the ESP32 to label the CSV data.

However, despite our best efforts, the amount of data we could ethically collect was limited within our time frame.

### How we calculated physical features without phase data


