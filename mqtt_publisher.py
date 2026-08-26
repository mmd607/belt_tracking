# -*- coding: utf-8 -*-
"""
mqtt_publisher.py
===================
پل ارتباطی اختیاری با پروتکل MQTT برای انتقال آمار شمارش به سیستم‌های
بالادستی کارخانه (مثلاً SCADA، Dashboard یا PLC از طریق Gateway).

این ماژول فقط زمانی فعال می‌شود که ENABLE_MQTT در config.py برابر True
باشد. اگر کتابخانه‌ی paho-mqtt نصب نباشد یا اتصال برقرار نشود، برنامه‌ی
اصلی بدون توقف به کار خود ادامه می‌دهد (ارتباط MQTT هرگز نباید خط تولید
واقعی را متوقف کند).
"""

import json


class MQTTPublisher:
    def __init__(self, host, port, topic, client_id):
        self.topic = topic
        self.client = None
        self.connected = False

        try:
            import paho.mqtt.client as mqtt

            self.client = mqtt.Client(client_id=client_id)
            self.client.connect(host, port, keepalive=30)
            self.client.loop_start()
            self.connected = True
            print(f"[MQTT] اتصال به {host}:{port} برقرار شد.")
        except Exception as e:
            print(f"[MQTT] اتصال ناموفق بود، ادامه بدون MQTT: {e}")
            self.connected = False

    # ------------------------------------------------------------------ #
    def publish_count(self, total, ok, ng, event_status=None, object_id=None):
        if not self.connected:
            return

        payload = {
            "total": total,
            "ok": ok,
            "ng": ng,
            "last_event_status": event_status,
            "last_object_id": object_id,
        }
        try:
            self.client.publish(self.topic, json.dumps(payload))
        except Exception as e:
            print(f"[MQTT] خطا در ارسال پیام: {e}")

    # ------------------------------------------------------------------ #
    def close(self):
        if self.client is not None and self.connected:
            self.client.loop_stop()
            self.client.disconnect()
