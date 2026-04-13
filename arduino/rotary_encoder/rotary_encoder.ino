// // 인크리멘탈 엔코더 핀 정의
// const int encoderPinA = 2; // A 채널
// const int encoderPinB = 3; // B 채널

// // 엔코더 상태 및 위치 변수
// volatile int encoderPos = 0;
// int encoderLastPos = 0;
// const int pulsesPerRevolution = 200*2; // 엔코더의 한 회전당 펄스 수

// void setup() {
//   // 시리얼 통신 시작
//   Serial.begin(9600);

//   // 핀 모드 설정
//   pinMode(encoderPinA, INPUT_PULLUP);
//   pinMode(encoderPinB, INPUT_PULLUP);

//   // 인터럽트 설정
//   attachInterrupt(digitalPinToInterrupt(encoderPinA), readEncoder, CHANGE);
// }

// void loop() {
//   if (encoderPos != encoderLastPos) {
//     encoderLastPos = encoderPos;

//     // 현재 각도 계산 (360도를 펄스 수로 나누어 계산)
//     float angle = (float)(encoderPos % pulsesPerRevolution) / pulsesPerRevolution * 360.0;
//     // if (angle < 0) {
//     //   angle += 360.0; // 각도가 음수인 경우 360을 더해 양수로 만듦
//     // }

//     Serial.print("Angle: ");
//     Serial.println(angle);
//   }
// }

// // 인크리멘탈 엔코더 읽기 함수
// void readEncoder() {
//   int aState = digitalRead(encoderPinA);
//   int bState = digitalRead(encoderPinB);

//   if (aState != bState) {
//     encoderPos++;
//   } else {
//     encoderPos--;
//   }
// }

// 인크리멘탈 엔코더 핀 정의
const int encoderPinA = 2; // A 채널
const int encoderPinB = 3; // B 채널

// 엔코더 상태 및 위치 변수
volatile long encoderPos = 0;
long encoderLastPos = 0;
const int pulsesPerRevolution = 200*2; // 엔코더의 한 회전당 펄스 수

void setup() {
  // 시리얼 통신 시작
  Serial.begin(9600);

  // 핀 모드 설정
  pinMode(encoderPinA, INPUT_PULLUP);
  pinMode(encoderPinB, INPUT_PULLUP);

  // 인터럽트 설정
  attachInterrupt(digitalPinToInterrupt(encoderPinA), readEncoder, CHANGE);
  attachInterrupt(digitalPinToInterrupt(encoderPinB), readEncoder, CHANGE);
}

void loop() {
  if (encoderPos != encoderLastPos) {
    encoderLastPos = encoderPos;

    // 현재 각도 계산 (360도를 펄스 수로 나누어 계산)
    float angle = (float)(encoderPos % pulsesPerRevolution) / pulsesPerRevolution * 360.0;
    // if (angle < 0) angle += 360.0;

    Serial.print("Angle: ");
    Serial.println(angle);
  }
}

// 인크리멘탈 엔코더 읽기 함수
void readEncoder() {
  static int lastA = LOW;
  int newA = digitalRead(encoderPinA);
  int newB = digitalRead(encoderPinB);

  if (newA != lastA) { // A 채널 상태가 변화했을 때
    if (newA == newB) {
      encoderPos++; // CW 회전
    } else {
      encoderPos--; // CCW 회전
    }
  }
  lastA = newA; // 마지막 A 채널 상태 저장
}