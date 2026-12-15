import React, { useState } from 'react';
import { api } from '../services/api';
import { X, Upload, Car, AlertTriangle, CheckCircle, Sparkles } from 'lucide-react';

interface NewClaimModalProps {
  isOpen: boolean;
  onClose: () => void;
  onClaimCreated: (claimId: string) => void;
}

export const NewClaimModal: React.FC<NewClaimModalProps> = ({
  isOpen,
  onClose,
  onClaimCreated,
}) => {
  const [scenarioHint, setScenarioHint] = useState<string>('fender_bender');
  const [policyholderName, setPolicyholderName] = useState<string>('Marcus Vance');
  const [vehicleMake, setVehicleMake] = useState<string>('Honda');
  const [vehicleModel, setVehicleModel] = useState<string>('Accord Sport');
  const [vehicleType, setVehicleType] = useState<string>('Sedan');
  const [vehicleYear, setVehicleYear] = useState<number>(2023);
  const [vehicleValue, setVehicleValue] = useState<number>(27500);
  const [policyAgeDays, setPolicyAgeDays] = useState<number>(140);
  const [incidentHour, setIncidentHour] = useState<number>(15);
  const [incidentLocation, setIncidentLocation] = useState<string>('Dallas, TX');
  const [policeReport, setPoliceReport] = useState<boolean>(true);
  const [witnessPresent, setWitnessPresent] = useState<boolean>(true);
  const [singleVehicle, setSingleVehicle] = useState<boolean>(false);
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);

  if (!isOpen) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSubmitting(true);
    try {
      const newClaim = await api.createClaim({
        scenario_hint: scenarioHint,
        policyholder_name: policyholderName,
        policy_number: `POL-TX-${Math.floor(10000 + Math.random() * 90000)}`,
        policy_age_days: Number(policyAgeDays),
        vehicle_vin: '1HGCR2F84NA' + Math.floor(100000 + Math.random() * 900000),
        vehicle_make: vehicleMake,
        vehicle_model: vehicleModel,
        vehicle_type: vehicleType,
        vehicle_year: Number(vehicleYear),
        vehicle_market_value: Number(vehicleValue),
        incident_hour: Number(incidentHour),
        incident_location: incidentLocation,
        location_discrepancy_miles: singleVehicle ? 45.0 : 8.2,
        shop_distance_miles: singleVehicle ? 35.0 : 4.5,
        incident_description: `Motor claim reported for ${vehicleMake} ${vehicleModel}. Automated AI damage assessment initiated.`,
        police_report_filed: policeReport,
        witness_present: witnessPresent,
        single_vehicle_accident: singleVehicle,
        injury_claimed: false,
        prior_claims_count_3yr: singleVehicle ? 2 : 0,
        delay_in_reporting_days: singleVehicle ? 6 : 1,
        driver_age: 38,
      });

      onClaimCreated(newClaim.id);
      onClose();
    } catch (err) {
      console.error('Failed to create claim', err);
      alert('Error creating claim. Check console for details.');
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-sm">
      <div className="bg-slate-900 border border-slate-800 rounded-2xl w-full max-w-2xl overflow-hidden shadow-2xl animate-in fade-in zoom-in-95 duration-200">
        <div className="flex items-center justify-between px-6 py-4 border-b border-slate-800 bg-slate-950/50">
          <div className="flex items-center gap-2.5">
            <Sparkles className="w-5 h-5 text-cyan-400" />
            <h3 className="font-bold text-lg text-white">New Motor Claim Intake</h3>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="p-6 space-y-4 max-h-[80vh] overflow-y-auto">
          {/* Scenario Selection */}
          <div>
            <label className="text-xs font-semibold text-slate-300 block mb-2">
              Select Vehicle Damage Test Scenario:
            </label>
            <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
              {[
                { id: 'fender_bender', name: 'Front Fender Bender', desc: 'Bumper & headlight dent' },
                { id: 't_bone_severe', name: 'T-Bone Side Impact', desc: 'Door intrusion & frame bend' },
                { id: 'rear_collision', name: 'Rear-End Crash', desc: 'Shattered bumper & light' },
                { id: 'windshield_crack', name: 'Windshield Crack', desc: 'Spider bullseye glass break' },
                { id: 'minor_scrape', name: 'Door Panel Scrape', desc: 'Cosmetic paint abrasion' },
              ].map((sc) => (
                <div
                  key={sc.id}
                  onClick={() => setScenarioHint(sc.id)}
                  className={`p-2.5 rounded-lg border text-xs cursor-pointer transition ${
                    scenarioHint === sc.id
                      ? 'bg-cyan-950/70 border-cyan-500 text-white shadow-sm'
                      : 'bg-slate-950 border-slate-800 text-slate-400 hover:border-slate-700'
                  }`}
                >
                  <strong className="block text-slate-200">{sc.name}</strong>
                  <span className="text-[11px] text-slate-500">{sc.desc}</span>
                </div>
              ))}
            </div>
          </div>

          {/* Vehicle Info */}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div>
              <label className="text-xs text-slate-400 block mb-1">Vehicle Make</label>
              <input
                type="text"
                value={vehicleMake}
                onChange={(e) => setVehicleMake(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded px-2.5 py-1.5 text-xs text-white"
                required
              />
            </div>
            <div>
              <label className="text-xs text-slate-400 block mb-1">Model</label>
              <input
                type="text"
                value={vehicleModel}
                onChange={(e) => setVehicleModel(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded px-2.5 py-1.5 text-xs text-white"
                required
              />
            </div>
            <div>
              <label className="text-xs text-slate-400 block mb-1">Vehicle Class</label>
              <select
                value={vehicleType}
                onChange={(e) => setVehicleType(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded px-2.5 py-1.5 text-xs text-white"
              >
                <option value="Sedan">Sedan</option>
                <option value="SUV">SUV</option>
                <option value="Truck">Truck</option>
                <option value="Luxury">Luxury</option>
                <option value="EV">Electric Vehicle (EV)</option>
              </select>
            </div>
          </div>

          {/* Claimant & Value */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            <div>
              <label className="text-xs text-slate-400 block mb-1">Policyholder Name</label>
              <input
                type="text"
                value={policyholderName}
                onChange={(e) => setPolicyholderName(e.target.value)}
                className="w-full bg-slate-950 border border-slate-800 rounded px-2.5 py-1.5 text-xs text-white"
                required
              />
            </div>
            <div>
              <label className="text-xs text-slate-400 block mb-1">Vehicle Market Value ($)</label>
              <input
                type="number"
                value={vehicleValue}
                onChange={(e) => setVehicleValue(Number(e.target.value))}
                className="w-full bg-slate-950 border border-slate-800 rounded px-2.5 py-1.5 text-xs text-white"
                required
              />
            </div>
          </div>

          {/* Incident Flags for Fraud Simulation */}
          <div className="bg-slate-950 p-3.5 rounded-xl border border-slate-800 space-y-2">
            <span className="text-xs font-semibold text-slate-300 block mb-1">
              Metadata & Fraud Screening Factors:
            </span>
            <div className="grid grid-cols-2 gap-3 text-xs">
              <div>
                <label className="text-slate-400 block mb-0.5">Policy Age (Days)</label>
                <input
                  type="number"
                  value={policyAgeDays}
                  onChange={(e) => setPolicyAgeDays(Number(e.target.value))}
                  className="w-full bg-slate-900 border border-slate-800 rounded px-2 py-1 text-xs text-white"
                />
                <span className="text-[10px] text-slate-500">&lt; 14 days triggers inception anomaly</span>
              </div>
              <div>
                <label className="text-slate-400 block mb-0.5">Crash Hour (0-23)</label>
                <input
                  type="number"
                  min="0"
                  max="23"
                  value={incidentHour}
                  onChange={(e) => setIncidentHour(Number(e.target.value))}
                  className="w-full bg-slate-900 border border-slate-800 rounded px-2 py-1 text-xs text-white"
                />
                <span className="text-[10px] text-slate-500">1-4 AM = nocturnal flag</span>
              </div>
            </div>

            <div className="flex items-center gap-6 pt-2 text-xs">
              <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={policeReport}
                  onChange={(e) => setPoliceReport(e.target.checked)}
                  className="rounded bg-slate-900 border-slate-700 text-cyan-600 focus:ring-0"
                />
                Police Report Filed
              </label>

              <label className="flex items-center gap-2 text-slate-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={singleVehicle}
                  onChange={(e) => setSingleVehicle(e.target.checked)}
                  className="rounded bg-slate-900 border-slate-700 text-cyan-600 focus:ring-0"
                />
                Single Vehicle Only
              </label>
            </div>
          </div>

          <div className="pt-2 flex justify-end gap-2.5">
            <button
              type="button"
              onClick={onClose}
              className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 text-xs font-medium"
            >
              Cancel
            </button>
            <button
              type="submit"
              disabled={isSubmitting}
              className="px-5 py-2 rounded-lg bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-white text-xs font-bold shadow-lg shadow-cyan-600/30 disabled:opacity-50 flex items-center gap-2"
            >
              {isSubmitting ? (
                <>
                  <div className="w-3.5 h-3.5 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                  <span>Running AI Assessment...</span>
                </>
              ) : (
                <span>Ingest & Run Assessment</span>
              )}
            </button>
          </div>
        </form>
      </div>
    </div>
  );
};
