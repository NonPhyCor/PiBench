all: libsensors.so

libsensors.so: temp_read.c
	gcc -O2 -Wall -Wextra -shared -fPIC temp_read.c -o libsensors.so

clean:
	rm -f libsensors.so

.PHONY: all clean
