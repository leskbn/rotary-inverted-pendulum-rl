
#include <DueTimer.h>

#define FS 1000.0
const float dt = 1 / FS;
#define FS_LOGGING 100.0
const float dt_logging = 0.01;

// pin 번호 설정
#define MOTOR_PIN 6
#define BRK_PIN 42
#define ENABLE_PIN 41
#define DIR_PIN 40
#define ENCODER_A 2
#define ENCODER_B 3

#define CCW 1
#define CW 0
#define OFF 1
#define ON 0

int flag=0;
volatile float t = 0.0;

long encoderCnt = 0;
const float ratio = 360.0 / (61.0 * 256.0 * 4.0);
float angle = 0.0;
float prev_angle = 0.0;
float angSpeed = 0.0;
float cmd_angleSpeed = 0.0;
float cmd_angle = 0.0;

int dir = CW;
int enable = OFF;
int PWMa = 0;

int mode = 0;  // 0 : any input;  1: step input
long cnt = 0;

float e_sum_a = 0.0; 
float e_prv_a = 0.0;
float e_drv_a = 0.0;

float kp_a = 95.0;
float ki_a = 11.0;
float kd_a = 0.9;

float value1 = 80;
const int pulsesPerRevolution = 200*2; // 엔코더의 한 회전당 펄스 수
float cur_angle;
void doEncoderA(){
encoderCnt += (digitalRead(ENCODER_A)==digitalRead(ENCODER_B))?1:-1;
}

void doEncoderB(){
encoderCnt += (digitalRead(ENCODER_A)==digitalRead(ENCODER_B))?-1:1;
}

float PID(float error)
{
  e_sum_a += error*dt;
  e_drv_a = (error-e_prv_a)/dt;
  e_prv_a = error;

  return kp_a * error + ki_a * e_sum_a + kd_a * e_drv_a;
}

void setPWM_Motor(float u)
{
  if( u >= 0 )
  {  
     if(dir == CCW) 
     {
       dir = CW;
       digitalWrite(DIR_PIN, CW);
     }
  }
  else
  {
    if(dir == CW)
    {
      dir = CCW;
      digitalWrite(DIR_PIN, CCW);
    }
    u = -u;
  }
  
  if(u<10) u = 0;
  if(u>4095) u = 250;
  
  PWMa = u;
  analogWrite(MOTOR_PIN, int(u));
}

void timerHandler0(){
  if(enable == OFF) {
    PWMa = 0;
    e_sum_a = 0.0;
    e_prv_a = 0.0;
    e_drv_a = 0.0;
    analogWrite(MOTOR_PIN, PWMa);
  }
  else{
    angle = encoderCnt * ratio;
    
    angSpeed = (angle - prev_angle) / dt;
    prev_angle = angle;
    float error_ang = cmd_angle - angle;
    PWMa = PID(error_ang);
    setPWM_Motor(PWMa);
  }
}

void setup() {

  Serial.begin(115200);

  pinMode(ENCODER_A, INPUT_PULLUP);
  attachInterrupt(ENCODER_A, doEncoderA, CHANGE);

  pinMode(ENCODER_B, INPUT_PULLUP);
  attachInterrupt(ENCODER_B, doEncoderB, CHANGE);

  pinMode(BRK_PIN, OUTPUT);
  digitalWrite(BRK_PIN, ON);
  
  pinMode(DIR_PIN, OUTPUT);
  digitalWrite(DIR_PIN, CW);

  pinMode(ENABLE_PIN, OUTPUT);
  digitalWrite(ENABLE_PIN, ON);

  analogWriteResolution(8);
  pinMode(MOTOR_PIN, OUTPUT);
  analogWrite(MOTOR_PIN , OFF);

  Timer0.attachInterrupt(timerHandler0);
  Timer0.setFrequency(FS);
  Timer0.start();
  
}

void loop() {
  if(Serial.available())
  {
    char ch = Serial.read();
    if(ch == 'o')
    {
      enable = 1 - enable;
      digitalWrite(ENABLE_PIN, enable);

      if(enable == ON){
        flag=1;
      }
      else{
        Serial.end();
        flag=0;
      }
    }

    if(ch == 'd')
    {
      float value1 = Serial.parseFloat();
      cmd_angle = float(value1);
      
    }
    if(ch == 'i')
    {
      cmd_angle = 0;
      mode = 1 - mode;
    }
  }
  Serial.println(angle);
}
