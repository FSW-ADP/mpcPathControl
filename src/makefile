NVCC=nvcc
CUDAFLAGS= -arch=sm_30
OPT= -g -G
RM=/bin/rm -f
all: cuda_steer_control
main: cuda_steer_control.o main.o
	${NVCC} ${OPT} -o main cuda_steer_control.o main.o

main.o: main.cpp
	${NVCC} ${OPT} ${CUDAFLAGS} -std=c++11 -c main.cpp

cuda_steer_control.o: cuda_steer_control.cu
	$(NVCC) ${OPT} $(CUDAFLAGS)	-std=c++11 -c cuda_steer_control.cu

cuda_steer_control: cuda_steer_control.o main.o
	${NVCC} ${CUDAFLAGS} -o cuda_steer_control cuda_steer_control.o main.o

clean:
	${RM} *.o cuda_steer_control

# https://docs.google.com/document/d/e/2PACX-1vStJ4SiboX3JeoPpNxnNS6kr8UB-SurWjqvSUUVd9dCmEOcjGZMQGhQicAFItnlwjr165BAEEVU3JQ_/pub
