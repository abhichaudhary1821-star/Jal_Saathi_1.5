import smtplib
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import requests
from datetime import datetime

class AlertRouter:
    def __init__(self, db=None):
        self.db = db
        self.mock_contacts = {
            "ministry": [
                {"name": "Ministry of Jal Shakti", "email": "secy-mowr@nic.in"},
                {"name": "National Water Mission", "email": "nwm@nic.in"}
            ],
            "state": [
                {"name": "Punjab Water Resources", "email": "punjabwater@nic.in"},
                {"name": "Manipur Water Resources", "email": "manipurwater@nic.in"}
            ],
            "ndrf": [
                {"name": "NDRF HQ", "email": "ndrf-hq@nic.in"},
                {"name": "State Control Room", "email": "scr@nic.in"}
            ]
        }
    
    def dispatch_alert(self, alert_type, district, state, message, recipients=None):
        ts = datetime.utcnow().isoformat()
        selected_contacts = []
        
        if recipients:
            for r in recipients:
                if r in self.mock_contacts:
                    selected_contacts.extend(self.mock_contacts[r])
        
        if self.db:
            alert_id = self.db.log_alert(
                title=alert_type,
                message=f"{district}, {state}: {message}",
                recipients=", ".join([c.get("name", "") for c in selected_contacts]),
                timestamp=ts,
                status="sent",
                dispatcher="mock"
            )
        else:
            alert_id = None
        
        return {
            "alert_type": alert_type,
            "district": district,
            "state": state,
            "message": message,
            "recipients": [c.get("name", "") for c in selected_contacts],
            "timestamp": ts,
            "alert_id": alert_id
        }


class AlertSystem:
    def __init__(self):
        self.twilio_sid = os.getenv("TWILIO_SID")
        self.twilio_token = os.getenv("TWILIO_TOKEN")
        self.twilio_phone = os.getenv("TWILIO_PHONE")
        self.smtp_email = os.getenv("SMTP_EMAIL")
        self.smtp_password = os.getenv("SMTP_PASSWORD")
        self.alert_subscribers = []
    
    def add_subscriber(self, email, phone, name, state=None, district=None):
        self.alert_subscribers.append({
            "email": email,
            "phone": phone,
            "name": name,
            "state": state,
            "district": district,
            "subscribed_at": datetime.now().isoformat()
        })
        return len(self.alert_subscribers)
    
    def remove_subscriber(self, email):
        self.alert_subscribers = [s for s in self.alert_subscribers if s["email"] != email]
    
    def send_sms(self, phone, message):
        if not self.twilio_sid:
            print(f"[SMS Mock] To: {phone}, Message: {message}")
            return {"status": "mock", "message": message}
        
        try:
            url = f"https://api.twilio.com/2010-04-01/Accounts/{self.twilio_sid}/Messages.json"
            auth = (self.twilio_sid, self.twilio_token)
            data = {"To": phone, "From": self.twilio_phone, "Body": message}
            resp = requests.post(url, auth=auth, data=data, timeout=10)
            return resp.json()
        except Exception as e:
            return {"error": str(e)}
    
    def send_email(self, to_email, subject, body):
        if not self.smtp_email:
            print(f"[Email Mock] To: {to_email}, Subject: {subject}")
            return {"status": "mock"}
        
        try:
            msg = MIMEMultipart()
            msg["From"] = self.smtp_email
            msg["To"] = to_email
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "html"))
            
            server = smtplib.SMTP("smtp.gmail.com", 587)
            server.starttls()
            server.login(self.smtp_email, self.smtp_password)
            server.sendmail(self.smtp_email, to_email, msg.as_string())
            server.quit()
            return {"status": "sent"}
        except Exception as e:
            return {"error": str(e)}
    
    def check_and_alert(self, flood_risk, groundwater_level, state, district, river_level=None):
        alerts = []
        
        if flood_risk == 1:
            alert_msg = f"🚨 FLOOD ALERT: High flood risk detected in {district}, {state}!"
            if river_level:
                alert_msg += f" River level: {river_level}m."
            alert_msg += " Take precautionary measures immediately."
            alerts.append({
                "type": "flood",
                "severity": "high",
                "message": alert_msg
            })
        
        if groundwater_level < 10:
            alert_msg = f"⚠️ GROUNDWATER ALERT: Critical low groundwater ({groundwater_level}m) in {district}, {state}. Consider water conservation measures."
            alerts.append({
                "type": "groundwater",
                "severity": "critical",
                "message": alert_msg
            })
        elif groundwater_level < 15:
            alert_msg = f"💧 GROUNDWATER WARNING: Low groundwater ({groundwater_level}m) in {district}, {state}. Monitor usage."
            alerts.append({
                "type": "groundwater",
                "severity": "moderate",
                "message": alert_msg
            })
        
        for subscriber in self.alert_subscribers:
            if subscriber.get("state") == state or subscriber.get("state") is None:
                for alert in alerts:
                    if subscriber.get("phone"):
                        self.send_sms(subscriber["phone"], alert["message"])
                    if subscriber.get("email"):
                        self.send_email(
                            subscriber["email"],
                            f"JalSaathi Alert: {alert['type'].title()}",
                            f"<h3>Water Alert</h3><p>{alert['message']}</p>"
                        )
        
        return alerts
    
    def get_alert_history(self):
        return self.alert_subscribers


class WaterQualityAnalyzer:
    def __init__(self):
        self.quality_thresholds = {
            "ph": {"min": 6.5, "max": 8.5, "ideal": 7.0},
            "tds": {"max": 500, "ideal": 200},
            "turbidity": {"max": 5, "ideal": 1},
            "chloride": {"max": 250, "ideal": 100},
            "nitrate": {"max": 45, "ideal": 10},
            "fluoride": {"max": 1.5, "ideal": 0.5},
            "iron": {"max": 0.3, "ideal": 0.1},
            "arsenic": {"max": 0.01, "ideal": 0}
        }
    
    def analyze_sample(self, sample_data):
        results = {
            "overall_status": "good",
            "parameters": {},
            "recommendations": []
        }
        
        for param, value in sample_data.items():
            if param in self.quality_thresholds:
                threshold = self.quality_thresholds[param]
                status = "good"
                
                if value < threshold["min"]:
                    status = "low"
                    results["recommendations"].append(f"Increase {param.upper()} - too acidic/low mineral")
                elif value > threshold["max"]:
                    status = "unsafe"
                    results["recommendations"].append(f"Reduce {param.upper()} - exceeds safe limits")
                elif value > threshold.get("ideal", 0) * 1.5:
                    status = "moderate"
                
                if status == "unsafe":
                    results["overall_status"] = "unsafe"
                
                results["parameters"][param] = {
                    "value": value,
                    "status": status,
                    "threshold": threshold
                }
        
        if not results["recommendations"]:
            results["recommendations"].append("Water quality is within acceptable limits. Continue monitoring.")
        
        return results
    
    def get_regional_quality(self, state):
        quality_data = {
            "Punjab": {"ph": 7.2, "tds": 350, "turbidity": 2, "chloride": 120, "nitrate": 15, "fluoride": 0.4},
            "Maharashtra": {"ph": 7.5, "tds": 420, "turbidity": 3, "chloride": 150, "nitrate": 25, "fluoride": 0.8},
            "Rajasthan": {"ph": 8.1, "tds": 600, "turbidity": 4, "chloride": 200, "nitrate": 35, "fluoride": 1.2},
            "West Bengal": {"ph": 6.8, "tds": 280, "turbidity": 8, "chloride": 80, "nitrate": 12, "fluoride": 0.3},
            "Assam": {"ph": 6.5, "tds": 150, "turbidity": 12, "chloride": 40, "nitrate": 8, "fluoride": 0.1},
            "Gujarat": {"ph": 7.8, "tds": 480, "turbidity": 3, "chloride": 180, "nitrate": 30, "fluoride": 1.0},
            "Karnataka": {"ph": 7.3, "tds": 380, "turbidity": 2, "chloride": 110, "nitrate": 20, "fluoride": 0.6},
            "Tamil Nadu": {"ph": 7.6, "tds": 520, "turbidity": 5, "chloride": 160, "nitrate": 28, "fluoride": 0.9},
        }
        return quality_data.get(state, {"ph": 7.0, "tds": 300, "turbidity": 3, "chloride": 100, "nitrate": 15, "fluoride": 0.5})


class MonsoonForecast:
    def __init__(self):
        self.monsoon_periods = {
            "southwest": {"start": "June", "end": "September", "regions": ["Karnataka", "Kerala", "Tamil Nadu", "Maharashtra", "Gujarat"]},
            "northeast": {"start": "June", "end": "October", "regions": ["Assam", "West Bengal", "Odisha", "Bihar", "Jharkhand"]},
            "winter": {"start": "October", "end": "December", "regions": ["Tamil Nadu", "Andhra Pradesh", "Odisha"]}
        }
    
    def get_seasonal_forecast(self, state, year=2026):
        base_rainfall = {
            "Punjab": {"june": 45, "july": 180, "august": 150, "september": 50},
            "Maharashtra": {"june": 120, "july": 280, "august": 220, "september": 100},
            "Assam": {"june": 280, "july": 380, "august": 320, "september": 240},
            "West Bengal": {"june": 180, "july": 300, "august": 280, "september": 180},
            "Gujarat": {"june": 80, "july": 220, "august": 180, "september": 70},
            "Rajasthan": {"june": 30, "july": 120, "august": 100, "september": 40},
            "Bihar": {"june": 140, "july": 260, "august": 240, "september": 140},
            "Odisha": {"june": 160, "july": 280, "august": 250, "september": 150}
        }
        
        monthly_data = base_rainfall.get(state, {"june": 100, "july": 200, "august": 180, "september": 90})
        
        forecast = []
        months = ["june", "july", "august", "september"]
        for i, month in enumerate(months):
            variance = (hash(f"{state}{year}{i}") % 30 - 15) / 100
            predicted = monthly_data[month] * (1 + variance)
            forecast.append({
                "month": month.capitalize(),
                "predicted_rainfall": round(predicted, 1),
                "normal_rainfall": monthly_data[month],
                "anomaly": f"{'+' if variance > 0 else ''}{round(variance * 100, 1)}%",
                "flood_probability": "high" if predicted > monthly_data[month] * 1.2 else "normal"
            })
        
        return {
            "state": state,
            "year": year,
            "monsoon_type": "southwest" if state in self.monsoon_periods["southwest"]["regions"] else "northeast",
            "forecast": forecast,
            "onset_date": "June 1" if state in ["Kerala", "Maharashtra", "Karnataka"] else "June 15",
            "withdrawal_date": "September 30" if state in ["Gujarat", "Rajasthan"] else "October 15"
        }
    
    def get_regional_summary(self):
        return {
            "north": {"states": ["Punjab", "Haryana", "Rajasthan", "Uttar Pradesh"], "normal_rainfall": 650},
            "central": {"states": ["Madhya Pradesh", "Chhattisgarh", "Maharashtra"], "normal_rainfall": 900},
            "east": {"states": ["Bihar", "Jharkhand", "West Bengal", "Odisha"], "normal_rainfall": 1200},
            "northeast": {"states": ["Assam", "Meghalaya", "Arunachal Pradesh"], "normal_rainfall": 2500},
            "south": {"states": ["Karnataka", "Tamil Nadu", "Kerala", "Telangana", "Andhra Pradesh"], "normal_rainfall": 850},
            "west": {"states": ["Gujarat", "Goa", "Maharashtra"], "normal_rainfall": 700}
        }


class WaterManagementAI:
    def __init__(self):
        self.recharge_methods = {
            "rainwater_harvesting": {"cost": "medium", "effectiveness": "high", "suitable_for": ["urban", "rural"]},
            "check_dams": {"cost": "low", "effectiveness": "medium", "suitable_for": ["rural"]},
            "recharge_wells": {"cost": "high", "effectiveness": "high", "suitable_for": ["urban"]},
            " percolation_tanks": {"cost": "low", "effectiveness": "medium", "suitable_for": ["rural"]},
            "artificial_recharge": {"cost": "high", "effectiveness": "very high", "suitable_for": ["urban", "industrial"]},
            "watershed_development": {"cost": "medium", "effectiveness": "high", "suitable_for": ["rural"]}
        }
    
    def analyze_water_security(self, state, district, groundwater_level, rainfall, population):
        security_score = 70
        
        if groundwater_level < 10:
            security_score -= 30
        elif groundwater_level < 15:
            security_score -= 15
        
        per_capita_water = (groundwater_level * 1000000) / population if population > 0 else 0
        if per_capita_water < 1000:
            security_score -= 20
        elif per_capita_water < 1700:
            security_score -= 10
        
        if rainfall < 500:
            security_score -= 15
        elif rainfall > 2000:
            security_score += 10
        
        security_level = "critical" if security_score < 40 else "stressed" if security_score < 60 else "moderate" if security_score < 75 else "secure"
        
        return {
            "security_score": max(0, min(100, security_score)),
            "security_level": security_level,
            "state": state,
            "district": district,
            "groundwater_level": groundwater_level,
            "rainfall": rainfall,
            "per_capita_availability": round(per_capita_water, 2)
        }
    
    def get_recommendations(self, security_analysis):
        recommendations = []
        
        if security_analysis["security_level"] == "critical":
            recommendations.extend([
                {"priority": "urgent", "action": "Implement emergency groundwater recharge", "methods": ["rainwater_harvesting", "check_dams"]},
                {"priority": "urgent", "action": "Restrict groundwater extraction", "methods": ["regulatory_measures"]},
                {"priority": "high", "action": "Promote water-efficient agriculture", "methods": ["drip_irrigation"]}
            ])
        elif security_analysis["security_level"] == "stressed":
            recommendations.extend([
                {"priority": "high", "action": "Scale up rainwater harvesting", "methods": ["rainwater_harvesting", "recharge_wells"]},
                {"priority": "medium", "action": "Implement watershed development", "methods": ["watershed_development"]},
                {"priority": "medium", "action": "Improve irrigation efficiency", "methods": ["drip_irrigation"]}
            ])
        else:
            recommendations.extend([
                {"priority": "medium", "action": "Maintain groundwater levels through conservation", "methods": ["rainwater_harvesting"]},
                {"priority": "low", "action": "Continue monitoring and awareness", "methods": ["awareness_campaigns"]}
            ])
        
        recommendations.append({
            "priority": "ongoing",
            "action": "Plant native trees to improve soil moisture retention",
            "methods": ["afforestation"]
        })
        
        return recommendations
    
    def calculate_recharge_potential(self, area_sq_km, rainfall_mm):
        recharge_coefficient = 0.15
        potential = (area_sq_km * 1000000 * (rainfall_mm / 1000) * recharge_coefficient) / 1000000
        return round(potential, 2)
    
    def suggest_recharge_plan(self, state, district, area, rainfall, budget_tier):
        potential = self.calculate_recharge_potential(area, rainfall)
        
        suitable_methods = []
        for method, props in self.recharge_methods.items():
            if budget_tier == "low" and props["cost"] == "high":
                continue
            suitable_methods.append({
                "method": method.replace("_", " ").title(),
                "cost": props["cost"],
                "effectiveness": props["effectiveness"],
                "recharge_potential": f"{potential * 0.3 if props['effectiveness'] == 'high' else potential * 0.15} MLD"
            })
        
        return {
            "state": state,
            "district": district,
            "area_sq_km": area,
            "annual_rainfall_mm": rainfall,
            "total_recharge_potential_mld": potential,
            "recommended_methods": suitable_methods,
            "budget_category": budget_tier
        }
