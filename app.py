from flask import Flask, jsonify, render_template, request
from model_service import MandiLensService

app = Flask(__name__)
service = MandiLensService()

@app.get("/")
def home():
    return render_template("index.html")

@app.get("/api/overview")
def overview():
    return jsonify(service.overview())

@app.get("/api/options/states")
def states():
    return jsonify(service.options())

@app.get("/api/options/districts")
def districts():
    return jsonify({"items": service.districts(request.args.get("state", ""))})

@app.get("/api/options/markets")
def markets():
    return jsonify({"items": service.markets(request.args.get("state", ""), request.args.get("district", ""))})

@app.get("/api/options/varieties")
def varieties():
    return jsonify({"items": service.varieties(request.args.get("state", ""), request.args.get("district", ""), request.args.get("market", ""))})

@app.get("/api/options/grades")
def grades():
    return jsonify({"items": service.grades(request.args.get("state", ""), request.args.get("district", ""), request.args.get("market", ""), request.args.get("variety", ""))})

@app.get("/api/market")
def market():
    keys = ["state", "district", "market", "variety", "grade"]
    values = [request.args.get(k, "") for k in keys]
    if not all(values):
        return jsonify({"error": "Select state, district, mandi, variety and grade."}), 400
    result = service.market_data(*values)
    if result is None:
        return jsonify({"error": "No historical data found for this market selection."}), 404
    return jsonify(result)

@app.get("/api/outcomes")
def outcomes():
    keys = ["state", "district", "market", "variety", "grade"]
    values = [request.args.get(k, "") for k in keys]
    if not all(values):
        return jsonify({"error": "Select all market filters first."}), 400
    return jsonify(service.selling_outcomes(
        *values, regime=request.args.get("regime"), horizon=request.args.get("horizon")
    ))

@app.get("/api/evaluation")
def evaluation():
    return jsonify(service.overview())

@app.errorhandler(Exception)
def handle_error(error):
    app.logger.exception("Application error")
    return jsonify({"error": "An internal application error occurred.", "detail": str(error)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
