#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <linux/i2c-dev.h>

typedef struct vitals {
    double timestamp;
    double temperature_c;
    double voltage_v;
    double current_ma;
    double power_w;
} Vitals;

double get_timestamp() {
    struct timespec tp;
    if (clock_gettime(CLOCK_REALTIME, &tp) == 0) {
        return (double)tp.tv_sec + ((double)tp.tv_nsec / 1000000000.0);
    }
    return 0.0;
}

double get_tempread() {
    long int temp = 0;
    FILE *fp = fopen("/sys/class/thermal/thermal_zone0/temp", "r");
    if (fp == NULL) {
        return 0.0;
    }
    fscanf(fp, "%ld", &temp);
    fclose(fp);
    return (double)temp / 1000.0;
}

int i2c_init() {
    int fd = open("/dev/i2c-1", O_RDWR);
    if (fd < 0) {
        return -1;
    }
    int ioctl_status = ioctl(fd, I2C_SLAVE, 0x40);
    if (ioctl_status != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

Vitals get_vitals() {
    Vitals v;
    v.timestamp = get_timestamp();
    v.temperature_c = get_tempread();

    int fd = i2c_init();
    if (fd >= 0) {
        // I2C bus is bound to 0x40
        // Real INA219 register math will be inserted here
        v.voltage_v = 5.0;
        v.current_ma = 0.0;
        v.power_w = 0.0;
        close(fd);
    } else {
        // Fallback mock values
        v.voltage_v = 5.0;
        v.current_ma = 0.0;
        v.power_w = 0.0;
    }

    return v;
}

int main() {
    Vitals v = get_vitals();
    printf("%f\t%f\t%f\t%f\t%f\n", 
           v.timestamp, v.temperature_c, v.voltage_v, v.current_ma, v.power_w);
    return 0;
}
