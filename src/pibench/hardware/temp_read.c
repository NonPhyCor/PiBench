#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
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
    int sensor_ok; // 1 means valid I2C read, 0 means error/fallback
} Vitals;

//Persistent file descriptors
static int i2c_fd = -1;
static double g_shunt_ohms = 0.1;


static int write_reg16(uint8_t reg, uint16_t val) {
	if (i2c_fd < 0)
		return -1;
	uint8_t buf[3];
	buf[0] = reg;
	buf[1] = (uint8_t)((val >> 8) & 0xFF);  //MSB first
	buf[2] = (uint8_t)(val & 0xFF);		//LSB second;
	
	if(write(i2c_fd, buf, 3) != 3) 
		return -1;
	return 0;
}

static int read_reg16(uint8_t reg, uint16_t *outval) {
	if (i2c_fd < 0)
		return -1;
	if(write(i2c_fd, &reg, 1) != 1) 
		return -1;
	uint8_t buf[2];
	if(read(i2c_fd, buf, 2) != 2)
		return -1;

	*outval = (uint16_t)((buf[0] << 8) | buf[1]);
	return 0;
}


int sensors_init(const char *i2c_dev, int i2c_addr, double shunt_ohms) {
	if (i2c_fd >= 0) {
		close(i2c_fd);
		i2c_fd = -1;
	}
	int fd = open(i2c_dev, O_RDWR);
	if (fd < 0)
		return -1;
	if(ioctl(fd, I2C_SLAVE, i2c_addr) <0) {
		close(fd);
		return -1;
	}
	i2c_fd = fd;

	g_shunt_ohms = (shunt_ohms > 0.0) ? shunt_ohms : 0.1;

	if(write_reg16(0x00,0x399F) != 0) {
		close(i2c_fd);
		i2c_fd = -1;
		return -1;
	}
	uint16_t cal = (uint16_t)(0.04096 / (0.0001 *g_shunt_ohms));
	if (write_reg16(0x05, cal) != 0) {
		close(i2c_fd);
		i2c_fd = -1;
		return -1;
	}
	usleep(2000);
	return 0;
}

void sensors_close(void) {
	if(i2c_fd >=0) {
		close(i2c_fd);
		i2c_fd = -1;
	}
}

static double get_timestamp() {
    struct timespec tp;
    if (clock_gettime(CLOCK_REALTIME, &tp) == 0) {
        return (double)tp.tv_sec + ((double)tp.tv_nsec / 1000000000.0);
    }
    return 0.0;
}

static double get_tempread() {
    long int temp = 0;
    FILE *fp = fopen("/sys/class/thermal/thermal_zone0/temp", "r");
    if (fp == NULL) {
        return 0.0;
    }
    if(fscanf(fp, "%ld", &temp) != 1)
	    temp = 0;
    fclose(fp);
    return (double)temp / 1000.0;
}

Vitals get_vitals() {
    Vitals v;
    v.timestamp = get_timestamp();
    v.temperature_c = get_tempread();
    v.voltage_v = 0.0;
    v.current_ma = 0.0;
    v.power_w = 0.0;
    v.sensor_ok = 0;
	
    if(i2c_fd < 0)
	return v;
    uint16_t raw_shunt = 0;
    uint16_t raw_bus = 0;

    if(read_reg16(0x01, &raw_shunt) == 0 && read_reg16(0x02, &raw_bus) == 0) {
	    v.voltage_v = (double)(raw_bus >> 3) * 0.004;

	    int16_t signed_shunt = (int16_t)raw_shunt;
	    double v_shunt = (double)signed_shunt * 0.00001;

	    v.current_ma = (v_shunt/g_shunt_ohms) * 1000.0;

	    v.power_w = v.voltage_v * (v.current_ma / 1000.0);
	    v.sensor_ok = 1;
    }

    return v;
}

int main() {
    Vitals v = get_vitals();
    printf("%f\t%f\t%f\t%f\t%f\t%d\n", 
           v.timestamp, v.temperature_c, v.voltage_v, v.current_ma, v.power_w, v.sensor_ok);
    return 0;
}
