# NOVA — Test Plan

## 1. Overview

This document defines how NOVA will be tested to ensure that its features work correctly and reliably.

## 2. Testing Objectives

- Verify that microphone recording works.
- Verify speech-to-text accuracy.
- Verify LLM response generation.
- Verify text-to-speech output.
- Ensure conversation context is maintained.
- Ensure the UI remains responsive.
- Verify that errors are handled gracefully.

## 3. Component Testing

| Component | What to Test |
|---|---|
| Audio Capture | Microphone access and recording |
| STT | Conversion of audio into text |
| Conversation Manager | Message history and context |
| LLM | Response generation |
| TTS | Conversion of text into speech |
| Audio Playback | Correct audio output |
| UI | Buttons, transcript, and application states |

## 4. Integration Testing

Test whether the components work together correctly.

1. Record audio and pass it to STT.
2. Send recognized text to the LLM.
3. Receive and display the generated response.
4. Convert the response into speech.
5. Play the generated audio.

The complete pipeline should work without manual intervention between stages.

## 5. Functional Test Cases

| ID | Test Case | Expected Result |
|---|---|---|
| TC-01 | Start microphone recording | Audio is captured |
| TC-02 | Submit a voice recording | Text is recognized |
| TC-03 | Send a message to the LLM | Relevant response is generated |
| TC-04 | Generate speech | Audio output is produced |
| TC-05 | Play generated audio | Response is audible |
| TC-06 | Continue a conversation | Previous context is retained |
| TC-07 | Complete 10 conversation turns | Conversation context is maintained |
| TC-08 | Deny microphone permission | Clear error is displayed |
| TC-09 | Disconnect the LLM service | Application handles the failure |
| TC-10 | Process a request | UI remains responsive |

## 6. Performance and Reliability

Check that:

- The UI does not freeze during processing.
- Audio recording and playback work consistently.
- NOVA handles empty or unclear audio.
- Failed requests do not crash the application.
- Conversation history remains consistent during a session.

Performance measurements such as response time and speech recognition latency will be recorded during testing.

## 7. Testing Tools

- Pytest — Unit and integration tests.
- Manual testing — Microphone, speaker, and UI verification.
- Git — Track changes and test-related fixes.

## 8. Definition of Done

The MVP is ready when:

- All core voice interaction stages work.
- The complete voice pipeline operates successfully.
- Conversation context is maintained.
- The UI remains responsive.
- Critical errors are handled gracefully.
- The application runs successfully on macOS.