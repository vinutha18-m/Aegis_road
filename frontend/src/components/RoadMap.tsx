import L from 'leaflet';
import { AlertOctagon, CloudRain, Crosshair, HelpCircle, Image, Navigation, Play, RotateCcw, Search, ShieldAlert, Snowflake, Sun, Upload, Volume2 } from 'lucide-react';
import React, { useEffect, useRef, useState } from 'react';
import { MapContainer, Marker, Polyline, Popup, TileLayer, useMap, useMapEvent } from 'react-leaflet';

import 'leaflet/dist/leaflet.css';

interface PotholeMarker {
  id: number;
  lat: number;
  lng: number;
  severity: string;
  condition: string;
  description: string;
  photo_url: string | null;
  depth_cm: number;
  color: string;
  created_at: string;
}

interface FloodSegment {
  road_name: string;
  lat: number;
  lng: number;
  type: string;
  elevation_m: number;
  drainage_index: number;
  risk_level: string;
  description: string;
  color: string;
  is_active: boolean;
}

interface RouteCheckResponse {
  potholes: any[];
  flood_segments: any[];
  summary: string;
  groq_advice: string;
}

interface RoadMapProps {
  backendUrl: string;
}

// Preset coordinate coordinates for simulated map center (MS Ramaiah -> Yeshwanthpura corridor)
const CENTER_LAT = 13.0272;
const CENTER_LNG = 77.5565;

// Preset fallback direct line points (Ramaiah College -> Mathikere -> Yeshwanthpura)
const PRESET_ROUTE = [
  { lat: 13.0299, lng: 77.5643 }, // MS Ramaiah College main gate
  { lat: 13.0316, lng: 77.5607 }, // Mathikere main road
  { lat: 13.0298, lng: 77.5566 }, // Mathikere underpass
  { lat: 13.0270, lng: 77.5539 }, // Mathikere -> Yeshwanthpur link
  { lat: 13.0246, lng: 77.5513 }, // Yeshwanthpura junction
  { lat: 13.0227, lng: 77.5486 }  // Yeshwanthpura (destination)
];

// Friendly default labels for the from/to inputs
const DEFAULT_START_LABEL = "MS Ramaiah College, Bengaluru";
const DEFAULT_END_LABEL = "Yeshwanthpura, Bengaluru";

// Haversine formula to compute coordinate distances in JS
const haversine = (lat1: number, lon1: number, lat2: number, lon2: number) => {
  const R = 6371000; // meters
  const dLat = (lat2 - lat1) * Math.PI / 180;
  const dLon = (lon2 - lon1) * Math.PI / 180;
  const a = 
    Math.sin(dLat/2) * Math.sin(dLat/2) +
    Math.cos(lat1 * Math.PI / 180) * Math.cos(lat2 * Math.PI / 180) * 
    Math.sin(dLon/2) * Math.sin(dLon/2);
  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1-a));
  return R * c;
};

// Helper to create glowing HTML markers
const generateAlternativeRouteFallback = (primaryCoords: { lat: number; lng: number }[]) => {
  if (primaryCoords.length < 3) {
    return primaryCoords.map(c => ({ lat: c.lat + 0.001, lng: c.lng + 0.001 }));
  }
  return primaryCoords.map((c, i) => {
    if (i === 0 || i === primaryCoords.length - 1) return c;
    const mid = primaryCoords.length / 2;
    const factor = (mid - Math.abs(i - mid)) / mid;
    return {
      lat: c.lat + 0.0025 * factor,
      lng: c.lng - 0.0025 * factor
    };
  });
};

const calculateCoordsDistance = (coords: { lat: number; lng: number }[]) => {
  let dist = 0;
  for (let i = 0; i < coords.length - 1; i++) {
    dist += haversine(coords[i].lat, coords[i].lng, coords[i + 1].lat, coords[i + 1].lng);
  }
  return dist / 1000;
};

const SEEDED_FLOOD_ZONES = [
  { road_name: "Mathikere Underpass", lat: 13.0298, lng: 77.5566, elevation_m: 5.0, drainage_index: 0.14, historic_floods: 16, blockage_likelihood: 0.92 },
  { road_name: "Yeshwanthpura Junction Dip", lat: 13.0246, lng: 77.5513, elevation_m: 6.4, drainage_index: 0.22, historic_floods: 9, blockage_likelihood: 0.70 },
  { road_name: "Cubbon Underpass", lat: 12.9745, lng: 77.5992, elevation_m: 5.2, drainage_index: 0.12, historic_floods: 14, blockage_likelihood: 0.90 },
  { road_name: "Ulsoor Lake Ring Road", lat: 12.9818, lng: 77.6152, elevation_m: 8.5, drainage_index: 0.28, historic_floods: 5, blockage_likelihood: 0.40 },
  { road_name: "Silk Board Underpass Junction", lat: 12.9172, lng: 77.6228, elevation_m: 6.0, drainage_index: 0.15, historic_floods: 22, blockage_likelihood: 0.95 },
  { road_name: "Outer Ring Road Dip", lat: 12.9556, lng: 77.6402, elevation_m: 6.2, drainage_index: 0.18, historic_floods: 12, blockage_likelihood: 0.85 },
  { road_name: "Majestic Low-pass", lat: 12.9782, lng: 77.5695, elevation_m: 4.8, drainage_index: 0.10, historic_floods: 18, blockage_likelihood: 0.95 },
  { road_name: "High-ground Bypass", lat: 12.9865, lng: 77.5880, elevation_m: 24.5, drainage_index: 0.85, historic_floods: 0, blockage_likelihood: 0.05 }
];

interface PointOfInterest {
  id: string;
  name: string;
  category: string;
  icon: string;
  lat: number;
  lng: number;
  description: string;
  photo_url: string;
  iconColor: string;
}

// Seeded POIs / captured field imagery along the MS Ramaiah College -> Yeshwanthpura corridor.
// Photos live in frontend/public/poi so they render without the backend being up.
const POINTS_OF_INTEREST: PointOfInterest[] = [
  {
    id: "ramaiah-pothole",
    name: "MSR Nagar Road Damage",
    category: "Pothole Hazard",
    icon: "🕳️",
    lat: 13.0301,
    lng: 77.5638,
    description: "Cluster of deep potholes captured outside Ramaiah College main gate.",
    photo_url: "/poi/pothole_ramaiah.jpg",
    iconColor: "#f43f5e"
  },
  {
    id: "ramaiah-hospital",
    name: "M.S. Ramaiah Memorial Hospital",
    category: "Hospital",
    icon: "🏥",
    lat: 13.0288,
    lng: 77.5648,
    description: "24x7 emergency and trauma care, 400 m from the route start.",
    photo_url: "/poi/hospital.jpg",
    iconColor: "#ef4444"
  },
  {
    id: "mathikere-temple",
    name: "Mathikere Anjaneya Swamy Temple",
    category: "Temple",
    icon: "🛕",
    lat: 13.0322,
    lng: 77.5602,
    description: "Landmark temple on the Mathikere stretch; heavy footfall on weekends.",
    photo_url: "/poi/temple.jpg",
    iconColor: "#f59e0b"
  },
  {
    id: "mathikere-flood",
    name: "Mathikere Underpass Waterlogging",
    category: "Flood Zone",
    icon: "🌊",
    lat: 13.0298,
    lng: 77.5566,
    description: "Low-lying underpass that waterlogs within minutes of heavy rain.",
    photo_url: "/poi/flood_mathikere.jpg",
    iconColor: "#0ea5e9"
  },
  {
    id: "yeshwanthpur-traffic",
    name: "Yeshwanthpura Junction Congestion",
    category: "Traffic Hotspot",
    icon: "🚦",
    lat: 13.0246,
    lng: 77.5513,
    description: "Peak-hour bottleneck near Yeshwanthpur railway station approach.",
    photo_url: "/poi/traffic_yeshwanthpur.jpg",
    iconColor: "#8b5cf6"
  },
  {
    id: "yeshwanthpur-hotel",
    name: "Yeshwanthpur Stay & Rest Point",
    category: "Hotel",
    icon: "🏨",
    lat: 13.0227,
    lng: 77.5486,
    description: "Rest stop / hotel near the destination end of the route.",
    photo_url: "/poi/hotel.jpg",
    iconColor: "#22c55e"
  },
  {
    id: "mathikere-petrol",
    name: "Mathikere Fuel Station",
    category: "Petrol",
    icon: "⛽",
    lat: 13.0270,
    lng: 77.5540,
    description: "24x7 fuel stop midway along the Mathikere stretch.",
    photo_url: "/poi/petrol.jpg",
    iconColor: "#eab308"
  },
  {
    id: "yeshwanthpur-ev",
    name: "Yeshwanthpur EV Charging Hub",
    category: "EV Charging",
    icon: "🔌",
    lat: 13.0255,
    lng: 77.5520,
    description: "Fast-charging bays near the Yeshwanthpura approach road.",
    photo_url: "/poi/ev.jpg",
    iconColor: "#14b8a6"
  }
];

// Maps each AI Travel Assistant checkbox to the POI categories it controls.
// Hazard POIs (potholes, flooding, congestion) are deliberately absent — they are
// safety-critical, so they stay on the map regardless of the preference toggles.
const CATEGORY_TOGGLE_MAP: Record<string, string> = {
  "Hotel":       "hotels",
  "Petrol":      "petrol",
  "Hospital":    "hospitals",
  "Temple":      "temples",
  "EV Charging": "evCharging",
};

// A POI is shown when it lies within this distance of the currently plotted route.
const POI_ROUTE_RADIUS_M = 1200;

// How close the vehicle must get before an amenity is announced by voice.
// Wider than the 100m hazard radius on purpose: a pothole warning is only useful
// at the last moment, but "hospital ahead" has to arrive early enough that the
// driver can still act on it.
const POI_ANNOUNCE_RADIUS_M = 400;

// Only amenities are announced. Hazard-category POIs (Pothole Hazard, Flood
// Zone, Traffic Hotspot) already have their own spoken alerts in the navigation
// loop, and announcing them twice was worse than not at all.
const ANNOUNCEABLE_POI_CATEGORIES = new Set([
  "Hospital", "Petrol", "Hotel", "Temple", "EV Charging",
]);

// Spoken phrasing per category — a hospital is worth flagging as help nearby,
// a petrol pump only matters as a service.
const POI_VOICE_PHRASE: Record<string, (name: string, m: number) => string> = {
  "Hospital":    (n, m) => `Hospital ahead in ${m} metres. ${n}. Medical help available on this route.`,
  "Petrol":      (n, m) => `Fuel station ahead in ${m} metres. ${n}.`,
  "EV Charging": (n, m) => `EV charging point ahead in ${m} metres. ${n}.`,
  "Hotel":       (n, m) => `Hotel ahead in ${m} metres. ${n}.`,
  "Temple":      (n, m) => `${n} ahead in ${m} metres.`,
};

// Keep only the POIs that actually fall along the plotted from -> to route,
// and order them by how far along the route they appear.
const filterPOIsForRoute = (coords: { lat: number; lng: number }[]) => {
  if (!coords || coords.length === 0) return [];
  return POINTS_OF_INTEREST
    .map((poi) => {
      let nearest = Infinity;
      let nodeIndex = 0;
      coords.forEach((node, idx) => {
        const dist = haversine(node.lat, node.lng, poi.lat, poi.lng);
        if (dist < nearest) {
          nearest = dist;
          nodeIndex = idx;
        }
      });
      return { ...poi, distanceFromRoute: nearest, nodeIndex };
    })
    .filter((poi) => poi.distanceFromRoute <= POI_ROUTE_RADIUS_M)
    .sort((a, b) => a.nodeIndex - b.nodeIndex);
};

const VEHICLE_THRESHOLDS: Record<string, { severe: number; critical: number; name: string }> = {
  scooter: { severe: 3, critical: 7, name: "Scooter / Two-Wheeler" },
  sedan:   { severe: 6, critical: 11, name: "Sedan / Hatchback" },
  suv:     { severe: 10, critical: 16, name: "SUV / Compact SUV" },
  truck:   { severe: 15, critical: 22, name: "Heavy Truck / Bus" }
};

const countPotholesForRoute = (coords: { lat: number; lng: number }[], hazards: PotholeMarker[], vehicleProfile: string) => {
  let count = 0;
  const checked = new Set<number>();
  const threshold = VEHICLE_THRESHOLDS[vehicleProfile] || VEHICLE_THRESHOLDS.sedan;
  for (const node of coords) {
    for (const h of hazards) {
      if (!checked.has(h.id)) {
        const dist = haversine(node.lat, node.lng, h.lat, h.lng);
        if (dist < 60) {
          const isHazard = h.depth_cm >= (threshold.severe / 2);
          if (isHazard) {
            checked.add(h.id);
            count++;
          }
        }
      }
    }
  }
  return count;
};

const countFloodsForRoute = (coords: { lat: number; lng: number }[], weatherCondition: string) => {
  let count = 0;
  const checked = new Set<string>();
  for (const node of coords) {
    for (const zone of SEEDED_FLOOD_ZONES) {
      const key = `${zone.lat}_${zone.lng}`;
      if (!checked.has(key)) {
        const dist = haversine(node.lat, node.lng, zone.lat, zone.lng);
        if (dist < 120) {
          const isActiveFlood = (weatherCondition === "Rainy" && zone.drainage_index < 0.6) || (weatherCondition === "Snowy");
          if (isActiveFlood) {
            checked.add(key);
            count++;
          }
        }
      }
    }
  }
  return count;
};

const createGlowingIcon = (color: string, size = 12) => {
  return L.divIcon({
    className: 'custom-glow-marker',
    html: `<div style="background-color: ${color}; width: ${size}px; height: ${size}px; border-radius: 50%; border: 2px solid white; box-shadow: 0 0 10px ${color};"></div>`,
    iconSize: [size, size],
    iconAnchor: [size / 2, size / 2]
  });
};

// Emoji pin used for route POIs so temples/hospitals/hotels are distinguishable at a glance
const createPOIIcon = (emoji: string, color: string) => {
  return L.divIcon({
    className: 'custom-poi-marker',
    html: `<div style="background: ${color}; width: 28px; height: 28px; border-radius: 50% 50% 50% 4px; transform: rotate(-45deg); border: 2px solid white; box-shadow: 0 0 12px ${color}; display: flex; align-items: center; justify-content: center;"><span style="transform: rotate(45deg); font-size: 14px; line-height: 1;">${emoji}</span></div>`,
    iconSize: [28, 28],
    iconAnchor: [14, 28],
    popupAnchor: [0, -26]
  });
};

const vehicleIcon = L.divIcon({
  className: 'custom-vehicle-marker',
  html: `<div style="background-color: #3b82f6; width: 16px; height: 16px; border-radius: 50%; border: 2px solid white; display: flex; align-items: center; justify-content: center; box-shadow: 0 0 12px #3b82f6;"><div style="width: 6px; height: 6px; background-color: white; border-radius: 50%;"></div></div>`,
  iconSize: [16, 16],
  iconAnchor: [8, 8]
});

// Map View Controller to programmatically center map dynamically
const ChangeView: React.FC<{ center: [number, number]; zoom: number }> = ({ center, zoom }) => {
  const map = useMap();
  useEffect(() => {
    map.setView(center, zoom);
  }, [center, zoom]);
  return null;
};

export const RoadMap: React.FC<RoadMapProps> = ({ backendUrl }) => {
  const [mapLayer, setMapLayer] = useState<'streets' | 'satellite'>('streets');
  const [weather, setWeather] = useState<'Sunny' | 'Rainy' | 'Snowy'>('Sunny');
  
  // Viewport centering state
  const [mapCenter, setMapCenter] = useState<[number, number]>([CENTER_LAT, CENTER_LNG]);
  
  // Database markers
  const [hazards, setHazards] = useState<PotholeMarker[]>([]);
  const [floodSegments, setFloodSegments] = useState<FloodSegment[]>([]);
  
  // Route selection
  const [startPoint, setStartPoint] = useState<{ lat: number; lng: number } | null>(PRESET_ROUTE[0]);
  const [endPoint, setEndPoint] = useState<{ lat: number; lng: number } | null>(PRESET_ROUTE[PRESET_ROUTE.length - 1]);
  const [routeCoordinates, setRouteCoordinates] = useState<{ lat: number; lng: number }[]>(PRESET_ROUTE);
  const [isSettingLocation, setIsSettingLocation] = useState<'start' | 'end' | null>(null);
  
  // Controlled text inputs for geocoding / coords
  const [startInput, setStartInput] = useState<string>(DEFAULT_START_LABEL);
  const [endInput, setEndInput] = useState<string>(DEFAULT_END_LABEL);
  // Keeps the friendly default labels visible instead of being overwritten by coords on mount
  const isFirstRouteSync = useRef<boolean>(true);
  
  // Route hazards & advice
  const [routeReport, setRouteReport] = useState<RouteCheckResponse | null>(null);
  const [isCheckingRoute, setIsCheckingRoute] = useState<boolean>(false);
  
  // Audio & Sounds
  const [isAudioEnabled, setIsAudioEnabled] = useState<boolean>(true);
  
  // Navigation Simulation
  const [isNavigating, setIsNavigating] = useState<boolean>(false);
  const [navStepIndex, setNavStepIndex] = useState<number>(0);
  const [vehiclePosition, setVehiclePosition] = useState<{ lat: number; lng: number } | null>(null);
  const [hudAlert, setHudAlert] = useState<{
    type: 'pothole' | 'flood';
    severity: string;
    depth_cm?: number;
    message: string;
    details?: string;
    instruction?: string;
    id?: number;
  } | null>(null);
  const navigationTimerRef = useRef<any>(null);

  // Available routes and selected index state
  const [availableRoutes, setAvailableRoutes] = useState<any[]>([]);
  const [selectedRouteIndex, setSelectedRouteIndex] = useState<number>(0);
  const [vehicleProfile, setVehicleProfile] = useState<'scooter' | 'sedan' | 'suv' | 'truck'>('sedan');
  const [isVoiceActive, setIsVoiceActive] = useState<boolean>(false);
  const [isNightMode, setIsNightMode] = useState<boolean>(false);

  // AI Travel Assistant states
  const [aiQuery, setAiQuery] = useState<string>('');
  const [selectedCategories, setSelectedCategories] = useState<Record<string, boolean>>({
    hotels: true,
    petrol: true,
    hospitals: true,
    temples: false,
    evCharging: true
  });
  const [fuelLevel, setFuelLevel] = useState<number>(65);
  const [driveDuration, setDriveDuration] = useState<number>(45);
  const [aiPreferenceSummary, setAiPreferenceSummary] = useState<string>('AI Travel Assistant is ready. Set your preferences and click Run.');

  // Form uploader states
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [uploadDepth, setUploadDepth] = useState<number>(8);
  const [uploadSeverity, setUploadSeverity] = useState<string>("MEDIUM");
  const [uploadSource, setUploadSource] = useState<string>("Browser Emulator");
  const [uploadCondition, setUploadCondition] = useState<string>("pothole");
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [uploadStatus, setUploadStatus] = useState<string | null>(null);

  // Permanent maintenance log (GET /maintenance-report). Separate from the live
  // map hazards, which expire after 12h — these persist until marked resolved.
  interface HazardLogItem {
    id: number;
    lat: number | null;
    lon: number | null;
    condition: string;
    severity: string;
    detection_count: number;
    message: string;
    place: string | null;
    source: string;
    status: string;
    detected_at_iso: string | null;
    has_location: boolean;
  }
  const [hazardLog, setHazardLog] = useState<HazardLogItem[]>([]);
  const [hazardLogTotal, setHazardLogTotal] = useState<number>(0);

  const fetchHazardLog = React.useCallback(async () => {
    try {
      const res = await fetch(`${backendUrl}/maintenance-report?status=OPEN&limit=25`);
      if (!res.ok) return;
      const data = await res.json();
      setHazardLog(data.items ?? []);
      setHazardLogTotal(data.open_total ?? 0);
    } catch {
      // Backend down — leave the last known log on screen rather than blanking it.
    }
  }, [backendUrl]);

  useEffect(() => { fetchHazardLog(); }, [fetchHazardLog]);

  // Sync inputs with map selection coordinate outputs
  useEffect(() => {
    if (startPoint && !isFirstRouteSync.current) {
      setStartInput(`${startPoint.lat.toFixed(6)}, ${startPoint.lng.toFixed(6)}`);
    }
  }, [startPoint]);

  useEffect(() => {
    if (endPoint) {
      if (isFirstRouteSync.current) {
        isFirstRouteSync.current = false;
      } else {
        setEndInput(`${endPoint.lat.toFixed(6)}, ${endPoint.lng.toFixed(6)}`);
      }
      fetchDestinationWeather(endPoint.lat, endPoint.lng);
    }
  }, [endPoint]);

  // POIs (temple, hospital, hotel, traffic, flood, pothole imagery) that lie along
  // the currently plotted from -> to route, then narrowed to the categories ticked
  // in the AI Travel Assistant. Drives both the sidebar list and the map markers,
  // so unticking a box removes its pins and photos from both at once.
  const poisOnRoute = React.useMemo(
    () => filterPOIsForRoute(routeCoordinates),
    [routeCoordinates]
  );

  const routePOIs = React.useMemo(
    () => poisOnRoute.filter((poi) => {
      const toggleKey = CATEGORY_TOGGLE_MAP[poi.category];
      // Categories with no checkbox (hazards) are always shown.
      return toggleKey === undefined || selectedCategories[toggleKey];
    }),
    [poisOnRoute, selectedCategories]
  );

  // POIs already announced this trip. The navigation tick runs every 1.5s, so
  // without this a hospital would be re-announced ~15 times while driving past
  // it. Reset when a new run starts (see startNavigation).
  const announcedPOIsRef = useRef<Set<string>>(new Set());

  // Read inside the navigation interval, which is created once per run — a ref
  // keeps it seeing the current list as the user ticks categories mid-trip.
  const routePOIsRef = useRef(routePOIs);
  useEffect(() => { routePOIsRef.current = routePOIs; }, [routePOIs]);

  // Recalculate OSRM/Direct route polyline whenever points update
  useEffect(() => {
    if (startPoint && endPoint) {
      calculateRoadRoute(startPoint, endPoint);
    }
  }, [startPoint, endPoint]);

  // Fetch hazards on load
  const fetchHazards = async () => {
    try {
      const res = await fetch(`${backendUrl}/conditions`);
      if (res.ok) {
        const data = await res.json();
        setHazards(data);
      }
    } catch (e) {
      console.error("Error loading map hazards:", e);
    }
  };

  useEffect(() => {
    fetchHazards();
  }, [backendUrl]);

  // Recheck route hazards when weather conditions change
  useEffect(() => {
    if (routeCoordinates.length > 0) {
      queryRouteHazards();
    }
  }, [weather, routeCoordinates]);

  // Speak HUD alerts
  const triggerVoiceAlert = (text: string) => {
    if (!isAudioEnabled) return;
    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 1.05;
      window.speechSynthesis.speak(utterance);
    } catch (e) {
      console.error("Voice output error:", e);
    }
  };

  // Google-Maps style OSRM routing helper
  const calculateRoadRoute = async (start: { lat: number; lng: number }, end: { lat: number; lng: number }) => {
    try {
      const res = await fetch(
        `https://router.project-osrm.org/route/v1/driving/${start.lng},${start.lat};${end.lng},${end.lat}?overview=full&geometries=geojson&alternatives=true`
      );
      if (res.ok) {
        const data = await res.json();
        if (data.routes && data.routes.length > 0) {
          const fetchedRoutes = data.routes.map((r: any, idx: number) => {
            const coordinates = r.geometry.coordinates.map((c: [number, number]) => ({
              lat: c[1],
              lng: c[0]
            }));
            const distKm = r.distance / 1000;
            return {
              index: idx,
              name: idx === 0 ? "Primary Route" : `Alternative Route ${idx}`,
              coordinates,
              distance: distKm,
              duration: r.duration
            };
          });

          // If only 1 route was returned, generate a simulated detour
          if (fetchedRoutes.length === 1) {
            const altCoords = generateAlternativeRouteFallback(fetchedRoutes[0].coordinates);
            fetchedRoutes.push({
              index: 1,
              name: "Detour Route (Simulated)",
              coordinates: altCoords,
              distance: calculateCoordsDistance(altCoords),
              duration: fetchedRoutes[0].duration * 1.15
            });
          }

          setAvailableRoutes(fetchedRoutes);
          setSelectedRouteIndex(0);
          setRouteCoordinates(fetchedRoutes[0].coordinates);
          return;
        }
      }
    } catch (e) {
      console.error("OSRM route query failed. Falling back to direct path:", e);
    }

    // Direct fallback
    const primaryFallback = generateDirectRoute(start, end);
    const altFallback = generateAlternativeRouteFallback(primaryFallback);
    const fetchedRoutes = [
      {
        index: 0,
        name: "Primary Path (Direct)",
        coordinates: primaryFallback,
        distance: calculateCoordsDistance(primaryFallback),
        duration: (calculateCoordsDistance(primaryFallback) / 40) * 3600
      },
      {
        index: 1,
        name: "Detour Path (Direct)",
        coordinates: altFallback,
        distance: calculateCoordsDistance(altFallback),
        duration: (calculateCoordsDistance(altFallback) / 40) * 3600 * 1.15
      }
    ];
    setAvailableRoutes(fetchedRoutes);
    setSelectedRouteIndex(0);
    setRouteCoordinates(primaryFallback);
  };

  const fetchDestinationWeather = async (lat: number, lng: number) => {
    try {
      const res = await fetch(`https://api.open-meteo.com/v1/forecast?latitude=${lat}&longitude=${lng}&current_weather=true`);
      if (res.ok) {
        const data = await res.json();
        if (data.current_weather) {
          const code = data.current_weather.weathercode;
          let mappedWeather: 'Sunny' | 'Rainy' | 'Snowy' = 'Sunny';
          if ([51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99].includes(code)) {
            mappedWeather = 'Rainy';
          } else if ([71, 73, 75, 77, 85, 86].includes(code)) {
            mappedWeather = 'Snowy';
          }
          setWeather(mappedWeather);
          triggerVoiceAlert(`Destination weather is currently ${mappedWeather.toLowerCase()}. Route hazards updated.`);
        }
      }
    } catch (e) {
      console.error("Failed to fetch weather for destination:", e);
    }
  };

  const handleToggleCategory = (category: string) => {
    setSelectedCategories(current => ({
      ...current,
      [category]: !current[category]
    }));
  };

  const handleRunAIAssistant = () => {
    const activeCategories = Object.entries(selectedCategories)
      .filter(([, value]) => value)
      .map(([key]) => {
        if (key === 'evCharging') return 'EV Charging';
        return key[0].toUpperCase() + key.slice(1);
      })
      .join(', ') || 'none';

    setAiPreferenceSummary(
      aiQuery.trim()
        ? `Searching for: "${aiQuery.trim()}". Active categories: ${activeCategories}. Fuel: ${fuelLevel}%. Drive: ${driveDuration} mins.`
        : `Travel Assistant is ready. Active categories: ${activeCategories}. Fuel: ${fuelLevel}%. Drive: ${driveDuration} mins.`
    );
  };

  // Generate fallback direct routing mid-points
  const generateDirectRoute = (start: { lat: number; lng: number }, end: { lat: number; lng: number }) => {
    const nodes = [start];
    const mid1 = {
      lat: start.lat + (end.lat - start.lat) * 0.33 + (Math.random() - 0.5) * 0.002,
      lng: start.lng + (end.lng - start.lng) * 0.33
    };
    const mid2 = {
      lat: start.lat + (end.lat - start.lat) * 0.66 + (Math.random() - 0.5) * 0.002,
      lng: start.lng + (end.lng - start.lng) * 0.66
    };
    nodes.push(mid1, mid2, end);
    return nodes;
  };

  // geocoding search handler (OSM Nominatim)
  const handleSearchLocation = async (type: 'start' | 'end') => {
    const queryText = type === 'start' ? startInput : endInput;
    if (!queryText.trim()) return;

    // Check if user manually typed coordinates first e.g. "12.9716, 77.5946"
    const parsed = parseCoordinates(queryText);
    if (parsed) {
      if (type === 'start') {
        setStartPoint(parsed);
        setMapCenter([parsed.lat, parsed.lng]);
      } else {
        setEndPoint(parsed);
        setMapCenter([parsed.lat, parsed.lng]);
      }
      return;
    }

    // Otherwise, perform geocoding name search
    setIsCheckingRoute(true);
    try {
      const res = await fetch(
        `https://nominatim.openstreetmap.org/search?format=json&q=${encodeURIComponent(queryText)}&limit=1`,
        {
          headers: {
            'Accept-Language': 'en',
            'User-Agent': 'AegisRoad-Safety-Dashboard/1.0'
          }
        }
      );
      if (res.ok) {
        const data = await res.json();
        if (data && data.length > 0) {
          const coords = {
            lat: parseFloat(data[0].lat),
            lng: parseFloat(data[0].lon)
          };
          if (type === 'start') {
            setStartPoint(coords);
            setMapCenter([coords.lat, coords.lng]);
            triggerVoiceAlert(`Start location resolved to ${data[0].display_name.split(',')[0]}`);
          } else {
            setEndPoint(coords);
            setMapCenter([coords.lat, coords.lng]);
            triggerVoiceAlert(`Destination resolved to ${data[0].display_name.split(',')[0]}`);
          }
        } else {
          alert("Location not found. Try entering coordinates or a city/road name.");
        }
      }
    } catch (e) {
      console.error("Geocoding service error:", e);
    } finally {
      setIsCheckingRoute(false);
    }
  };

  const parseCoordinates = (text: string) => {
    const parts = text.split(',');
    if (parts.length === 2) {
      const lat = parseFloat(parts[0].trim());
      const lng = parseFloat(parts[1].trim());
      if (!isNaN(lat) && !isNaN(lng)) {
        return { lat, lng };
      }
    }
    return null;
  };

  // Locator GPS
  const handleUseCurrentLocation = () => {
    if (!navigator.geolocation) {
      alert("Geolocation is not supported by your browser.");
      return;
    }
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const coords = {
          lat: pos.coords.latitude,
          lng: pos.coords.longitude
        };
        setStartPoint(coords);
        setMapCenter([coords.lat, coords.lng]);
        triggerVoiceAlert("Start location updated to your device GPS.");
      },
      (err) => {
        alert("GPS geolocation failed: " + err.message);
      }
    );
  };

  // POST Route check API
  const queryRouteHazards = async () => {
    if (routeCoordinates.length < 2) return;
    setIsCheckingRoute(true);
    try {
      const res = await fetch(`${backendUrl}/route-check`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          route: routeCoordinates,
          weather: weather
        })
      });
      if (res.ok) {
        const data: RouteCheckResponse = await res.json();
        setRouteReport(data);
        setFloodSegments(data.flood_segments || []);
      }
    } catch (e) {
      console.error("Error loading route checks:", e);
    } finally {
      setIsCheckingRoute(false);
    }
  };

  // Reset route planner variables
  const handleResetRoute = () => {
    setStartPoint(null);
    setEndPoint(null);
    setRouteCoordinates([]);
    setRouteReport(null);
    setStartInput("");
    setEndInput("");
    setAvailableRoutes([]);
    setSelectedRouteIndex(0);
    stopNavigation();
  };

  const selectRoute = (idx: number) => {
    if (availableRoutes[idx]) {
      setSelectedRouteIndex(idx);
      setRouteCoordinates(availableRoutes[idx].coordinates);
      triggerVoiceAlert(`Switched to ${availableRoutes[idx].name}.`);
    }
  };

  // Driving simulator navigation
  const startNavigation = () => {
    if (routeCoordinates.length < 2) return;
    stopNavigation();
    setIsNavigating(true);
    setNavStepIndex(0);
    setVehiclePosition(routeCoordinates[0]);
    setMapCenter([routeCoordinates[0].lat, routeCoordinates[0].lng]);
    setHudAlert(null);
    // Fresh trip, so amenities announced on the previous run are eligible again.
    announcedPOIsRef.current.clear();

    const amenityCount = routePOIs.filter(
      (p) => ANNOUNCEABLE_POI_CATEGORIES.has(p.category)
    ).length;
    triggerVoiceAlert(
      amenityCount > 0
        ? `Starting active navigation. Monitoring road hazards, and ${amenityCount} `
          + `${amenityCount === 1 ? "amenity" : "amenities"} on this route.`
        : "Starting active navigation check. Monitoring road hazards."
    );
  };

  const stopNavigation = () => {
    setIsNavigating(false);
    setVehiclePosition(null);
    setHudAlert(null);
    if (navigationTimerRef.current) {
      clearInterval(navigationTimerRef.current);
    }
  };

  useEffect(() => {
    if (isNavigating && vehiclePosition) {
      navigationTimerRef.current = setTimeout(async () => {
        const nextIndex = navStepIndex + 1;
        if (nextIndex >= routeCoordinates.length) {
          stopNavigation();
          triggerVoiceAlert("You have arrived at your destination.");
          return;
        }

        const currentPos = routeCoordinates[navStepIndex];
        const nextPos = routeCoordinates[nextIndex];

        // Check for any pothole nearby (within 100m) in the client-side list
        const nearbyPothole = hazards.find(h => {
          const dist = haversine(nextPos.lat, nextPos.lng, h.lat, h.lng);
          return dist < 100;
        });

        // Also check for flood segments nearby
        const nearbyFlood = floodSegments.find(f => {
          const dist = haversine(nextPos.lat, nextPos.lng, f.lat, f.lng);
          return dist < 100 && f.is_active;
        });

        // --- DYNAMIC REAL-TIME REROUTING LOGIC ---
        // If a hazard is severe/critical, check if we have a safer alternative route
        const activeHasSevereHazard = nearbyFlood || (nearbyPothole && (nearbyPothole.severity === 'CRITICAL' || nearbyPothole.severity === 'SEVERE'));
        
        if (activeHasSevereHazard && availableRoutes.length > 1) {
          // Re-evaluate safest route
          const evaluatedAlternatives = availableRoutes.map(r => {
            const pCount = countPotholesForRoute(r.coordinates, hazards, vehicleProfile);
            const fCount = countFloodsForRoute(r.coordinates, weather);
            return { index: r.index, name: r.name, coordinates: r.coordinates, totalHazards: pCount + fCount };
          });

          const currentRouteInfo = evaluatedAlternatives.find(r => r.index === selectedRouteIndex);
          const dynamicSafest = evaluatedAlternatives.reduce((safest, current) => {
            return current.totalHazards < safest.totalHazards ? current : safest;
          }, evaluatedAlternatives[0]);

          if (currentRouteInfo && dynamicSafest.index !== selectedRouteIndex && dynamicSafest.totalHazards < currentRouteInfo.totalHazards) {
            triggerVoiceAlert(`Active hazard detected. Automatically rerouting to ${dynamicSafest.name} to avoid damage.`);
            setSelectedRouteIndex(dynamicSafest.index);
            setRouteCoordinates(dynamicSafest.coordinates);
            
            // Recalculate vehicle coordinate snap-index on the new detour route
            let minDistance = Infinity;
            let closestIdx = 0;
            for (let i = 0; i < dynamicSafest.coordinates.length; i++) {
              const d = haversine(nextPos.lat, nextPos.lng, dynamicSafest.coordinates[i].lat, dynamicSafest.coordinates[i].lng);
              if (d < minDistance) {
                minDistance = d;
                closestIdx = i;
              }
            }
            setNavStepIndex(closestIdx);
            setVehiclePosition(dynamicSafest.coordinates[closestIdx]);
            setMapCenter([dynamicSafest.coordinates[closestIdx].lat, dynamicSafest.coordinates[closestIdx].lng]);
            setHudAlert(null);
            return;
          }
        }
        // --- END OF REROUTING LOGIC ---

        setVehiclePosition(nextPos);
        setMapCenter([nextPos.lat, nextPos.lng]); // Pan map to follow vehicle
        setNavStepIndex(nextIndex);

        // Amenities the driver is approaching — hospital, fuel, EV charging and
        // so on. These were drawn on the map but never spoken, so a hospital on
        // the route gave the driver no help unless they were watching the screen.
        // Announced independently of the hazard branches below: a pothole
        // warning must not swallow "hospital ahead", they are different needs.
        const approaching = routePOIsRef.current
          .filter((poi) => ANNOUNCEABLE_POI_CATEGORIES.has(poi.category))
          .map((poi) => ({
            poi,
            dist: haversine(nextPos.lat, nextPos.lng, poi.lat, poi.lng),
          }))
          .filter(({ poi, dist }) =>
            dist < POI_ANNOUNCE_RADIUS_M && !announcedPOIsRef.current.has(poi.id))
          .sort((a, b) => a.dist - b.dist);

        if (approaching.length > 0) {
          const { poi, dist } = approaching[0];
          announcedPOIsRef.current.add(poi.id);
          const phrase = POI_VOICE_PHRASE[poi.category]
            ?? ((n: string, m: number) => `${n} ahead in ${m} metres.`);
          // Round to the nearest 50 m — "in 250 metres" is what a driver can use;
          // "in 237 metres" implies precision the simulated position lacks.
          triggerVoiceAlert(phrase(poi.name, Math.round(dist / 50) * 50));
        }

        if (nearbyPothole) {
          // Determine instruction and details based on severity
          let details = "Moderate road hazard. Moderate damage risk to tyres.";
          let instruction = "Action: Slow down slightly and proceed with caution.";
          if (nearbyPothole.severity === 'CRITICAL') {
            details = "Extreme shock risk. Severe threat of wheel rim buckling and suspension destruction.";
            instruction = "Action: Avoid driving above 15km/h. Steer around if safe.";
          } else if (nearbyPothole.severity === 'SEVERE') {
            details = "High impact risk. Danger of wheel misalignment or blowout.";
            instruction = "Action: Reduce speed below 25km/h. Keep firm grip on steering.";
          } else if (nearbyPothole.severity === 'MINOR') {
            details = "Minor surface dip. Standard light vibration.";
            instruction = "Action: Normal caution. Maintain speed.";
          }

          setHudAlert({
            type: 'pothole',
            severity: nearbyPothole.severity,
            depth_cm: nearbyPothole.depth_cm,
            message: nearbyPothole.description || `${nearbyPothole.severity} Pothole detected ahead.`,
            details,
            instruction,
            id: nearbyPothole.id
          });
          triggerVoiceAlert(`Alert: ${nearbyPothole.severity} pothole ahead, ${nearbyPothole.depth_cm} centimeters deep!`);
        } else if (nearbyFlood) {
          let details = "Significant water build-up on the lane. High risk of losing traction.";
          let instruction = "Action: Reduce speed to 20km/h, keep engine revs high to prevent exhaust flooding.";
          if (nearbyFlood.risk_level === 'Critical' || nearbyFlood.risk_level === 'High') {
            details = "Deep active flooding. Extremely high risk of engine hydro-lock and car floating.";
            instruction = "Action: STOP immediately. Reroute using detour.";
          }
          
          setHudAlert({
            type: 'flood',
            severity: nearbyFlood.risk_level.toUpperCase(),
            message: `Active flooding on ${nearbyFlood.road_name}.`,
            details,
            instruction
          });
          triggerVoiceAlert(`Warning: Flooded segment ahead on ${nearbyFlood.road_name}.`);
        } else {
          // If neither nearby pothole nor flood is found but backend /check returned something, fall back
          try {
            const res = await fetch(
              `${backendUrl}/check?lat=${nextPos.lat}&lon=${nextPos.lng}&prev_lat=${currentPos.lat}&prev_lon=${currentPos.lng}`
            );
            if (res.ok) {
              const checkData = await res.json();
              if (checkData.alert && checkData.details && checkData.details.length > 0) {
                const alertDetail = checkData.details[0];
                setHudAlert({
                  type: 'pothole',
                  severity: alertDetail.severity,
                  message: alertDetail.message,
                  details: "Road anomaly detected by vehicle sensors.",
                  instruction: "Action: Drive with caution."
                });
                triggerVoiceAlert(`Alert: ${alertDetail.severity} hazard ahead.`);
              } else {
                setHudAlert(null);
              }
            }
          } catch (e) {
            console.error("Navigation check error:", e);
            setHudAlert(null);
          }
        }
      }, 1500);
    }
    return () => {
      if (navigationTimerRef.current) clearTimeout(navigationTimerRef.current);
    };
  }, [isNavigating, navStepIndex, vehiclePosition, routeCoordinates, floodSegments, hazards, availableRoutes, selectedRouteIndex, weather, vehicleProfile]);

  // Form submission: Upload road image to FastAPI `/report`
  const handleUploadReport = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile) {
      alert("Please select a photo file to upload.");
      return;
    }
    setIsUploading(true);
    setUploadStatus(null);

    const form = new FormData();
    form.append("photo", uploadFile);
    form.append("lat", String(startPoint?.lat || CENTER_LAT));
    form.append("lng", String(startPoint?.lng || CENTER_LNG));
    form.append("depth_cm", String(uploadDepth));
    form.append("sensor_severity", uploadSeverity);
    form.append("source", uploadSource);
    form.append("condition", uploadCondition);

    try {
      const res = await fetch(`${backendUrl}/report`, {
        method: 'POST',
        body: form
      });
      if (res.ok) {
        const data = await res.json();
        setUploadStatus(
          `Success! Logged ${data.condition} at ${data.place ?? 'the given coordinates'}.`
        );
        setUploadFile(null);
        fetchHazards();    // live map markers
        fetchHazardLog();  // permanent maintenance log below
        triggerVoiceAlert("New road hazard reported. Map updated.");
      } else {
        setUploadStatus("Error: Server refused report format.");
      }
    } catch (err) {
      setUploadStatus("Connection failed. Is uvicorn running?");
    } finally {
      setIsUploading(false);
    }
  };

  // Map Click Event Handler (setting route points by map click)
  const MapClickHandler = () => {
    useMapEvent('click', (e) => {
      const coords = { lat: e.latlng.lat, lng: e.latlng.lng };
      if (isSettingLocation === 'start') {
        setStartPoint(coords);
        setIsSettingLocation(null);
        triggerVoiceAlert("Start location set via map click.");
      } else if (isSettingLocation === 'end') {
        setEndPoint(coords);
        setIsSettingLocation(null);
        triggerVoiceAlert("Destination point set via map click.");
      }
    });
    return null;
  };

  const triggerQuickReport = async (sourceType: 'button' | 'voice') => {
    const reportLat = vehiclePosition?.lat || startPoint?.lat || CENTER_LAT;
    const reportLng = vehiclePosition?.lng || startPoint?.lng || CENTER_LNG;
    const form = new FormData();
    form.append("photo", new Blob(), "quick_report.jpg");
    form.append("lat", String(reportLat));
    form.append("lng", String(reportLng));
    form.append("depth_cm", "12");
    form.append("sensor_severity", "SEVERE");
    form.append("source", sourceType === 'voice' ? "Hands-Free Voice Control" : "Quick Dashboard Tap");
    try {
      const res = await fetch(`${backendUrl}/report`, {
        method: 'POST',
        body: form
      });
      if (res.ok) {
        fetchHazards();
        triggerVoiceAlert(`Quick hazard logged at GPS coordinates.`);
      }
    } catch (e) {
      console.error("Quick report error:", e);
    }
  };

  const upvoteHazard = async (id: number) => {
    try {
      const res = await fetch(`${backendUrl}/conditions/${id}/upvote`, { method: 'POST' });
      if (res.ok) {
        fetchHazards();
        triggerVoiceAlert("Hazard verification upvoted.");
      }
    } catch (e) {
      console.error("Error upvoting hazard:", e);
    }
  };

  const clearHazard = async (id: number) => {
    try {
      const res = await fetch(`${backendUrl}/conditions/${id}/clear`, { method: 'POST' });
      if (res.ok) {
        fetchHazards();
        setHudAlert(null);
        triggerVoiceAlert("Marking pothole hazard as cleared.");
      }
    } catch (e) {
      console.error("Error clearing hazard:", e);
    }
  };

  // triggerQuickReport reads vehiclePosition/startPoint from its closure, which
  // is why they used to be effect dependencies. That was the bug: vehiclePosition
  // ticks continuously during navigation, so the recogniser was destroyed and
  // rebuilt on every GPS update — it never stayed alive long enough to hear a
  // command, re-announced itself each time, and the immediate stop()/start()
  // pair throws InvalidStateError in Chrome. Holding the handler in a ref keeps
  // the position fresh without re-subscribing.
  const quickReportRef = useRef(triggerQuickReport);
  useEffect(() => { quickReportRef.current = triggerQuickReport; });

  useEffect(() => {
    const SpeechRecognition = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SpeechRecognition) {
      if (isVoiceActive) {
        console.warn("SpeechRecognition unsupported in this browser — voice reporting needs Chrome or Edge.");
        triggerVoiceAlert("Voice reporting is not supported by this browser.");
      }
      return;
    }
    let recognition: any = null;
    if (isVoiceActive) {
      try {
        recognition = new SpeechRecognition();
        recognition.continuous = true;
        recognition.interimResults = false;
        recognition.lang = 'en-US';
        recognition.onresult = (event: any) => {
          const resultIndex = event.resultIndex;
          const transcript = event.results[resultIndex][0].transcript.toLowerCase();
          console.log("Voice command parsed:", transcript);
          if (transcript.includes("report pothole") || 
              transcript.includes("log pothole") || 
              transcript.includes("report hazard") ||
              transcript.includes("log hazard")) {
            quickReportRef.current("voice");
          }
        };
        recognition.onerror = (e: any) => {
          // 'not-allowed' means the mic permission was denied or the page is not
          // on a secure origin; 'no-speech' is routine and self-recovers via onend.
          console.error("Speech recognition error:", e.error || e);
          if (e.error === "not-allowed" || e.error === "service-not-allowed") {
            triggerVoiceAlert("Microphone access was blocked. Allow the mic to use voice reporting.");
            setIsVoiceActive(false);
          }
        };
        recognition.onend = () => {
          // Chrome ends the session every few seconds; restart to stay listening.
          // The cleanup below nulls this handler, so toggling off stops the loop.
          try { recognition.start(); } catch {}
        };
        recognition.start();
        triggerVoiceAlert("Voice reporting active. Say report pothole to log.");
      } catch (err) {
        console.error("Failed to start SpeechRecognition:", err);
      }
    }
    return () => {
      if (recognition) {
        try {
          recognition.onend = null;
          recognition.stop();
        } catch {}
      }
    };
  }, [isVoiceActive]);

  // Filter critical and severe hazards
  const criticalHazards = hazards.filter(h => h.severity === 'CRITICAL' || h.severity === 'SEVERE');

  // Compute hazard counts for all available routes
  const routesWithHazards = availableRoutes.map(r => {
    const pCount = countPotholesForRoute(r.coordinates, hazards, vehicleProfile);
    const fCount = countFloodsForRoute(r.coordinates, weather);
    const totalHazards = pCount + fCount;
    return {
      ...r,
      potholeCount: pCount,
      floodCount: fCount,
      totalHazards
    };
  });

  // Find safest route
  const safestRoute = routesWithHazards.reduce((safest, current) => {
    if (current.totalHazards < safest.totalHazards) {
      return current;
    } else if (current.totalHazards === safest.totalHazards) {
      // Tie breaker: shorter distance
      return current.distance < safest.distance ? current : safest;
    }
    return safest;
  }, routesWithHazards[0] || null);

  const recommendation = safestRoute && routesWithHazards.length > 1
    ? (safestRoute.index !== selectedRouteIndex && routesWithHazards[selectedRouteIndex]?.totalHazards > safestRoute.totalHazards
      ? {
          shouldDetour: true,
          message: `Detour Recommended: Switch to ${safestRoute.name} to bypass ${routesWithHazards[selectedRouteIndex].totalHazards - safestRoute.totalHazards} road hazard(s).`,
          targetIndex: safestRoute.index
        }
      : {
          shouldDetour: false,
          message: `Active path is currently the safest option (${routesWithHazards[selectedRouteIndex]?.totalHazards || 0} hazards detected).`
        })
    : null;

  return (
    <div 
      className={isNightMode ? 'hud-night-mode' : ''}
      style={{ display: 'grid', gridTemplateColumns: '380px 1fr', gap: '24px', height: 'calc(100vh - 120px)' }}
    >
      
      {/* Route Planner & Navigation Sidebar */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', height: '100%', overflowY: 'auto', paddingRight: '4px' }}>
        
        {/* Route Coordinates Input Panel */}
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <h3 style={{ fontSize: '15px', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Navigation size={18} style={{ color: 'var(--color-primary)' }} /> Live Google-Style Planner
          </h3>
          
          <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
            
            {/* Start Coords */}
            <div style={{ display: 'flex', gap: '8px', alignItems: 'center' }}>
              <div style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: 'var(--color-safe)' }}></div>
              <div style={{ flex: 1 }}>
                <div style={{ fontSize: '10px', color: 'var(--text-muted)' }}>START LOCATION</div>
                <input 
                  type="text" 
                  className="form-input" 
                  style={{ width: '100%', fontSize: '12px', padding: '4px 8px', background: 'rgba(0,0,0,0.3)', marginTop: '4px', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '6px', color: '#fff' }}
                  placeholder="e.g. Indiranagar, Bangalore"
                  value={startInput}
                  onChange={(e) => setStartInput(e.target.value)}
                  onKeyDown={(e) => { if (e.key === 'Enter') handleSearchLocation('start'); }}
                />
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', alignSelf: 'flex-end' }}>
                <button 
                  className="btn-secondary" 
                  style={{ padding: '4px 8px', fontSize: '11px', display: 'flex', alignItems: 'center', gap: '2px', height: '24px' }}
                  onClick={handleUseCurrentLocation}
                  title="Use GPS current location"
                >
                  <Crosshair size={11} /> GPS
                </button>
                <button 
                  className="btn-secondary" 
                  style={{ padding: '4px 8px', fontSize: '11px', display: 'flex', alignItems: 'center', gap: '2px', height: '24px' }}
                  onClick={() => handleSearchLocation('start')}
                  title="Search address"
                >
                  <Search size={11} /> Find
                </button>
              </div>
            </div>

            {/* Destination Coords */}
            <div style={{ display: 'flex', gap: '8px', alignItems: 'center', borderTop: '1px solid rgba(255,255,255,0.04)', paddingTop: '10px' }}>
              <div style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: 'var(--color-critical)' }}></div>
              <div style={{ flex: 1 }}>
                <div style={{ fontSize: '10px', color: 'var(--text-muted)' }}>DESTINATION POINT</div>
                <input 
                  type="text" 
                  className="form-input" 
                  style={{ width: '100%', fontSize: '12px', padding: '4px 8px', background: 'rgba(0,0,0,0.3)', marginTop: '4px', border: '1px solid rgba(255,255,255,0.08)', borderRadius: '6px', color: '#fff' }}
                  placeholder="e.g. Majestic, Bangalore"
                  value={endInput}
                  onChange={(e) => setEndInput(e.target.value)}
                  onKeyDown={(e) => { if (e.key === 'Enter') handleSearchLocation('end'); }}
                />
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '4px', alignSelf: 'flex-end' }}>
                <button 
                  className={`btn-secondary ${isSettingLocation === 'end' ? 'btn-primary' : ''}`}
                  style={{ padding: '4px 8px', fontSize: '11px', height: '24px' }}
                  onClick={() => setIsSettingLocation(isSettingLocation === 'end' ? null : 'end')}
                  title="Click destination on map"
                >
                  Map Click
                </button>
                <button 
                  className="btn-secondary" 
                  style={{ padding: '4px 8px', fontSize: '11px', display: 'flex', alignItems: 'center', gap: '2px', height: '24px' }}
                  onClick={() => handleSearchLocation('end')}
                  title="Search address"
                >
                  <Search size={11} /> Find
                </button>
              </div>
            </div>

          </div>

          <div style={{ display: 'flex', gap: '8px', marginTop: '4px' }}>
            <button 
              className="btn-primary" 
              style={{ flex: 1, padding: '8px 12px', fontSize: '12px' }}
              onClick={queryRouteHazards}
              disabled={routeCoordinates.length < 2 || isCheckingRoute}
            >
              {isCheckingRoute ? 'Analysing Path...' : 'Analyse Route Hazards'}
            </button>
            <button 
              className="btn-secondary" 
              style={{ padding: '8px' }}
              onClick={handleResetRoute}
              title="Reset routes"
            >
              <RotateCcw size={14} />
            </button>
          </div>
        </div>

        {/* Alternative Routes & Detours selector */}
        {availableRoutes.length > 0 && (
          <div className="glass-panel" style={{ padding: '16px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
            <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span>Available Routes</span>
              <span style={{ fontSize: '10px', color: 'var(--color-primary)' }}>OSRM Alternatives</span>
            </div>
            
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {routesWithHazards.map((r) => {
                const isSelected = r.index === selectedRouteIndex;
                return (
                  <div 
                    key={r.index}
                    onClick={() => selectRoute(r.index)}
                    className="hover-scale"
                    style={{
                      padding: '10px 12px',
                      borderRadius: '8px',
                      background: isSelected ? 'rgba(59, 130, 246, 0.15)' : 'rgba(255, 255, 255, 0.02)',
                      border: isSelected ? '1px solid var(--color-primary)' : '1px solid rgba(255, 255, 255, 0.06)',
                      cursor: 'pointer',
                      transition: 'all 0.2s ease',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center'
                    }}
                  >
                    <div>
                      <div style={{ fontSize: '12.5px', fontWeight: 700, color: isSelected ? 'white' : 'var(--text-muted)' }}>
                        {r.name}
                      </div>
                      <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginTop: '2px' }}>
                        {r.distance.toFixed(2)} km • {Math.round(r.duration / 60)} mins
                      </div>
                    </div>
                    
                    <div style={{ display: 'flex', gap: '6px' }}>
                      <span className="badge" style={{ 
                        fontSize: '9.5px', 
                        padding: '2px 6px', 
                        borderRadius: '4px',
                        background: r.potholeCount > 0 ? 'rgba(239, 68, 68, 0.15)' : 'rgba(16, 185, 129, 0.15)',
                        color: r.potholeCount > 0 ? 'var(--color-critical)' : 'var(--color-safe)',
                        border: `1px solid ${r.potholeCount > 0 ? 'rgba(239, 68, 68, 0.2)' : 'rgba(16, 185, 129, 0.2)'}`
                      }}>
                        {r.potholeCount} {r.potholeCount === 1 ? 'Pothole' : 'Potholes'}
                      </span>
                      {r.floodCount > 0 && (
                        <span className="badge" style={{ 
                          fontSize: '9.5px', 
                          padding: '2px 6px', 
                          borderRadius: '4px',
                          background: 'rgba(239, 68, 68, 0.15)',
                          color: 'var(--color-critical)',
                          border: '1px solid rgba(239, 68, 68, 0.2)'
                        }}>
                          {r.floodCount} Flood
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

            {recommendation && (
              <div style={{ 
                marginTop: '4px', 
                padding: '10px', 
                borderRadius: '6px', 
                fontSize: '11.5px', 
                background: recommendation.shouldDetour ? 'rgba(234, 179, 8, 0.1)' : 'rgba(16, 185, 129, 0.08)',
                border: `1px solid ${recommendation.shouldDetour ? 'rgba(234, 179, 8, 0.25)' : 'rgba(16, 185, 129, 0.2)'}`,
                color: recommendation.shouldDetour ? '#fef08a' : '#a7f3d0'
              }}>
                <div style={{ fontWeight: 700, marginBottom: '2px', display: 'flex', alignItems: 'center', gap: '4px' }}>
                  <ShieldAlert size={12} /> AegisRoad Navigator Recommendation
                </div>
                <div>{recommendation.message}</div>
                {recommendation.shouldDetour && (
                  <button 
                    onClick={() => selectRoute(recommendation.targetIndex!)}
                    className="btn-primary" 
                    style={{ 
                      marginTop: '8px', 
                      width: '100%', 
                      padding: '4px 8px', 
                      fontSize: '10.5px', 
                      background: 'var(--color-primary)', 
                      borderColor: 'rgba(255,255,255,0.1)'
                    }}
                  >
                    Accept Detour & Reroute
                  </button>
                )}
              </div>
            )}
          </div>
        )}

        {/* Advanced Driver Controls Panel */}
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Advanced Driver Settings</div>
          
          {/* Vehicle Profile Selector */}
          <div>
            <div style={{ fontSize: '11px', color: 'var(--text-muted)', marginBottom: '6px' }}>ACTIVE VEHICLE PROFILE</div>
            <select 
              className="form-input" 
              style={{ width: '100%', padding: '6px', fontSize: '12px', background: 'rgba(0,0,0,0.3)' }}
              value={vehicleProfile}
              onChange={(e) => setVehicleProfile(e.target.value as any)}
            >
              <option value="scooter">🛵 Scooter / Two-Wheeler (Sensitive)</option>
              <option value="sedan">🚗 Sedan / Hatchback (Standard)</option>
              <option value="suv">🚙 SUV / Compact SUV (Resilient)</option>
              <option value="truck">🚛 Heavy Truck / Bus (Ignored Bumps)</option>
            </select>
          </div>

          {/* Quick Reporting & Voice Control Toggles */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
            <button 
              className={isVoiceActive ? 'btn-primary' : 'btn-secondary'}
              style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px', padding: '8px 4px', fontSize: '11px' }}
              onClick={() => setIsVoiceActive(!isVoiceActive)}
              title="Voice reporting mode"
            >
              🎙️ {isVoiceActive ? 'Voice: ON' : 'Voice Mode'}
            </button>
            <button 
              className={isNightMode ? 'btn-primary' : 'btn-secondary'}
              style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px', padding: '8px 4px', fontSize: '11px' }}
              onClick={() => {
                setIsNightMode(!isNightMode);
                triggerVoiceAlert(`HUD ${!isNightMode ? 'Night Mode' : 'Standard Mode'} active.`);
              }}
              title="Toggle dark HUD theme"
            >
              🌙 {isNightMode ? 'Night: ON' : 'HUD Night'}
            </button>
          </div>

          {/* Points of Interest found along the selected from → to route */}
          <div style={{ marginTop: '14px', padding: '14px', borderRadius: '12px', background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.08)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>On This Route</div>
              <span style={{ fontSize: '10px', color: 'var(--color-primary)' }}>{routePOIs.length} place{routePOIs.length === 1 ? '' : 's'} found</span>
            </div>

            {routePOIs.length === 0 ? (
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.5 }}>
                {poisOnRoute.length > 0 ? (
                  <>All {poisOnRoute.length} place{poisOnRoute.length === 1 ? ' is' : 's are'} hidden by your preferences. Tick a category above to show {poisOnRoute.length === 1 ? 'it' : 'them'}.</>
                ) : (
                  <>No seeded imagery on this route. Try <strong style={{ color: 'var(--color-primary)' }}>MS Ramaiah College</strong> → <strong style={{ color: 'var(--color-primary)' }}>Yeshwanthpura</strong>.</>
                )}
              </div>
            ) : (
              <div style={{ display: 'grid', gap: '10px' }}>
                {routePOIs.map((poi) => (
                  <button
                    key={poi.id}
                    onClick={() => {
                      setMapCenter([poi.lat, poi.lng]);
                      triggerVoiceAlert(`${poi.name} ahead on your route.`);
                    }}
                    className="btn-secondary"
                    style={{
                      width: '100%',
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      gap: '10px',
                      padding: '8px 10px',
                      fontSize: '11px',
                      borderRadius: '10px',
                      background: 'rgba(255,255,255,0.04)',
                      border: `1px solid ${poi.iconColor}44`,
                      color: 'white',
                      textAlign: 'left'
                    }}
                  >
                    <img
                      src={poi.photo_url}
                      alt={poi.name}
                      style={{ width: '46px', height: '38px', objectFit: 'cover', borderRadius: '6px', flexShrink: 0, border: `1px solid ${poi.iconColor}66` }}
                    />
                    <span style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: '3px', flex: 1, minWidth: 0 }}>
                      <strong style={{ fontSize: '11.5px', color: poi.iconColor }}>{poi.icon} {poi.name}</strong>
                      <span style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
                        {poi.category} · {Math.round(poi.distanceFromRoute)} m off route
                      </span>
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Quick Pothole Report Button */}
          <button
            onClick={() => triggerQuickReport('button')}
            className="btn-primary"
            style={{ 
              width: '100%', 
              background: 'linear-gradient(135deg, #f43f5e, #be123c)', 
              borderColor: 'rgba(255,255,255,0.15)',
              display: 'flex', 
              alignItems: 'center', 
              justifyContent: 'center', 
              gap: '6px', 
              padding: '10px 12px', 
              fontSize: '12px',
              fontWeight: 800,
              boxShadow: '0 4px 14px rgba(244, 63, 94, 0.2)' 
            }}
          >
            ⚠️ Tap to Quick-Report Pothole
          </button>
        </div>

        {/* AI Travel Assistant Panel */}
        <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Search size={14} style={{ color: 'var(--color-primary)' }} /> AI Travel Assistant
          </div>

          <div style={{ fontSize: '12px', color: 'var(--text-primary)', lineHeight: 1.4 }}>
            Enter your travel preferences or ask AegisRoad to suggest nearby points of interest.
          </div>

          <input
            type="text"
            className="form-input"
            placeholder="e.g. Find petrol and hospital near me"
            value={aiQuery}
            onChange={(e) => setAiQuery(e.target.value)}
            style={{ width: '100%', padding: '8px 10px', fontSize: '12px', background: 'rgba(0,0,0,0.3)', border: '1px solid rgba(255,255,255,0.1)', borderRadius: '8px', color: '#fff' }}
          />

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: '8px' }}>
            {[
              { key: 'hotels', label: 'Hotels' },
              { key: 'petrol', label: 'Petrol' },
              { key: 'hospitals', label: 'Hospitals' },
              { key: 'temples', label: 'Temples' },
              { key: 'evCharging', label: 'EV Charging' }
            ].map(option => (
              <label
                key={option.key}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  fontSize: '11px',
                  background: 'rgba(255,255,255,0.04)',
                  borderRadius: '8px',
                  padding: '8px 10px',
                  cursor: 'pointer'
                }}
              >
                <input
                  type="checkbox"
                  checked={selectedCategories[option.key]}
                  onChange={() => handleToggleCategory(option.key)}
                  style={{ width: '14px', height: '14px' }}
                />
                {option.label}
              </label>
            ))}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px' }}>
            <div>
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', marginBottom: '4px' }}>Fuel Level</div>
              <input
                type="range"
                min="0"
                max="100"
                value={fuelLevel}
                onChange={(e) => setFuelLevel(Number(e.target.value))}
                className="slider-input"
              />
              <div style={{ fontSize: '11px', color: '#fff', textAlign: 'right' }}>{fuelLevel}%</div>
            </div>
            <div>
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', marginBottom: '4px' }}>Drive Duration</div>
              <input
                type="range"
                min="10"
                max="120"
                value={driveDuration}
                onChange={(e) => setDriveDuration(Number(e.target.value))}
                className="slider-input"
              />
              <div style={{ fontSize: '11px', color: '#fff', textAlign: 'right' }}>{driveDuration} mins</div>
            </div>
          </div>

          <button
            className="btn-primary"
            style={{ width: '100%', padding: '10px 12px', fontSize: '12px' }}
            onClick={handleRunAIAssistant}
          >
            Run Assistant
          </button>

          <div style={{ fontSize: '11px', color: 'var(--text-muted)', background: 'rgba(255,255,255,0.03)', borderRadius: '10px', padding: '10px' }}>
            {aiPreferenceSummary}
          </div>
        </div>

        {/* Live Weather Forecast Panel */}
        <div className="glass-panel" style={{ padding: '16px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
          <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>Environmental Weather Simulation</div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '8px' }}>
            <button 
              className={weather === 'Sunny' ? 'btn-primary' : 'btn-secondary'}
              style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '4px', padding: '8px 6px', fontSize: '11px' }}
              onClick={() => setWeather('Sunny')}
            >
              <Sun size={14} /> Sunny
            </button>
            <button 
              className={weather === 'Rainy' ? 'btn-primary' : 'btn-secondary'}
              style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '4px', padding: '8px 6px', fontSize: '11px' }}
              onClick={() => setWeather('Rainy')}
            >
              <CloudRain size={14} /> Rainy
            </button>
            <button 
              className={weather === 'Snowy' ? 'btn-primary' : 'btn-secondary'}
              style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '4px', padding: '8px 6px', fontSize: '11px' }}
              onClick={() => setWeather('Snowy')}
            >
              <Snowflake size={14} /> Snowy
            </button>
          </div>
        </div>

        {/* Interactive Hazard Upload Form (YOLO/ESP32 emulator) */}
        <div className="glass-panel" style={{ padding: '20px' }}>
          <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: '12px', display: 'flex', alignItems: 'center', gap: '6px' }}>
            <Upload size={14} style={{ color: 'var(--color-primary)' }} /> Log Hazard (FastAPI Emulator)
          </div>

          <form onSubmit={handleUploadReport} style={{ display: 'flex', flexDirection: 'column', gap: '10px', fontSize: '12px' }}>
            {/* File input */}
            <div style={{ position: 'relative', border: '1px dashed rgba(255,255,255,0.1)', padding: '12px', borderRadius: '8px', textAlign: 'center', cursor: 'pointer', background: 'rgba(255,255,255,0.01)' }}>
              <input 
                type="file" 
                accept="image/*"
                style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', opacity: 0, cursor: 'pointer' }} 
                onChange={(e) => { if (e.target.files && e.target.files.length > 0) setUploadFile(e.target.files[0]) }}
              />
              <Image size={18} style={{ color: 'var(--text-muted)', marginBottom: '4px' }} />
              <div style={{ fontSize: '11px', color: uploadFile ? 'var(--color-safe)' : 'var(--text-muted)' }}>
                {uploadFile ? uploadFile.name : "Select Road JPEG/PNG File"}
              </div>
            </div>

            {/* Depth slider */}
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '4px' }}>
                <span style={{ color: 'var(--text-muted)' }}>Estimated Depth</span>
                <span className="code-font" style={{ fontWeight: 600 }}>{uploadDepth} cm</span>
              </div>
              <input 
                type="range" 
                className="slider-input" 
                min="1" 
                max="25" 
                value={uploadDepth}
                onChange={(e) => setUploadDepth(parseInt(e.target.value))}
              />
            </div>

            {/* What kind of road condition is being reported */}
            <div>
              <span style={{ color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>Road Condition</span>
              <select
                className="form-input"
                style={{ width: '100%', padding: '6px', fontSize: '11px', background: 'rgba(0,0,0,0.3)' }}
                value={uploadCondition}
                onChange={(e) => setUploadCondition(e.target.value)}
              >
                <option value="pothole">🕳️ Pothole</option>
                <option value="flood">🌊 Flooded Road</option>
                <option value="broken_surface">🧱 Broken Road Surface</option>
                <option value="crack">➰ Crack</option>
                <option value="debris">🪨 Debris</option>
              </select>
            </div>

            {/* Severity and Source grid */}
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
              <div>
                <span style={{ color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>Sensor Severity</span>
                <select 
                  className="form-input" 
                  style={{ width: '100%', padding: '6px', fontSize: '11px', background: 'rgba(0,0,0,0.3)' }}
                  value={uploadSeverity}
                  onChange={(e) => setUploadSeverity(e.target.value)}
                >
                  <option value="MINOR">💚 MINOR</option>
                  <option value="MEDIUM">💛 MEDIUM</option>
                  <option value="SEVERE">🧡 SEVERE</option>
                  <option value="CRITICAL">❤️ CRITICAL</option>
                </select>
              </div>
              <div>
                <span style={{ color: 'var(--text-muted)', display: 'block', marginBottom: '4px' }}>Source</span>
                <select 
                  className="form-input" 
                  style={{ width: '100%', padding: '6px', fontSize: '11px', background: 'rgba(0,0,0,0.3)' }}
                  value={uploadSource}
                  onChange={(e) => setUploadSource(e.target.value)}
                >
                  <option value="Browser Emulator">💻 Browser</option>
                  <option value="ESP32 CAM Stream">📷 ESP32-CAM</option>
                </select>
              </div>
            </div>

            <button 
              type="submit" 
              className="btn-primary" 
              style={{ width: '100%', padding: '8px 12px', fontSize: '12px', marginTop: '4px' }}
              disabled={isUploading || !uploadFile}
            >
              {isUploading ? "Processing YOLO model..." : "Submit File to /report"}
            </button>

            {uploadStatus && (
              <div style={{ fontSize: '11px', color: uploadStatus.includes("Success") ? 'var(--color-safe)' : 'var(--color-critical)', textAlign: 'center', marginTop: '4px' }}>
                {uploadStatus}
              </div>
            )}
          </form>

          {/* Permanent maintenance backlog — every logged hazard with when and where.
              Clean-road uploads are never recorded, so everything here needs repair. */}
          <div style={{ marginTop: '16px', borderTop: '1px solid rgba(255,255,255,0.08)', paddingTop: '12px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase' }}>
                Reported Hazards
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <span style={{ fontSize: '10px', color: 'var(--color-primary)' }}>{hazardLogTotal} open</span>
                <button
                  type="button"
                  onClick={fetchHazardLog}
                  style={{ fontSize: '10px', padding: '2px 8px', borderRadius: '6px', cursor: 'pointer',
                           background: 'rgba(255,255,255,0.06)', color: 'var(--text-muted)',
                           border: '1px solid rgba(255,255,255,0.1)' }}
                >
                  Refresh
                </button>
              </div>
            </div>

            {hazardLog.length === 0 ? (
              <div style={{ fontSize: '11px', color: 'var(--text-muted)', lineHeight: 1.5 }}>
                No hazards logged yet. Clean roads aren't recorded — submit a report or run a
                Camera Analyser scan that finds a pothole, flood, or broken surface.
              </div>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px', maxHeight: '260px', overflowY: 'auto' }}>
                {hazardLog.map((h) => {
                  const tone = h.severity === 'CRITICAL' ? 'var(--color-critical)'
                             : h.severity === 'SEVERE' || h.severity === 'HIGH' ? 'var(--color-rough)'
                             : h.severity === 'MEDIUM' ? 'var(--color-moderate)'
                             : 'var(--color-safe)';
                  const icon = h.condition === 'flood' ? '🌊'
                             : h.condition === 'broken_surface' ? '🧱'
                             : h.condition === 'crack' ? '➰'
                             : h.condition === 'debris' ? '🪨' : '🕳️';
                  return (
                    <div
                      key={h.id}
                      onClick={() => { if (h.has_location) setMapCenter([h.lat as number, h.lon as number]); }}
                      style={{
                        display: 'flex', flexDirection: 'column', gap: '3px',
                        padding: '8px 10px', borderRadius: '8px',
                        background: 'rgba(255,255,255,0.03)',
                        border: `1px solid ${tone}33`,
                        cursor: h.has_location ? 'pointer' : 'default'
                      }}
                    >
                      <div style={{ display: 'flex', justifyContent: 'space-between', gap: '8px' }}>
                        <strong style={{ fontSize: '11.5px', color: tone, textTransform: 'capitalize' }}>
                          {icon} {h.condition.replace('_', ' ')}
                          {h.detection_count > 1 && ` ×${h.detection_count}`}
                        </strong>
                        <span style={{ fontSize: '10px', color: tone }}>{h.severity}</span>
                      </div>

                      <div style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
                        🕒 {h.detected_at_iso ? h.detected_at_iso.replace('T', ' ') : 'unknown time'}
                      </div>

                      <div style={{ fontSize: '10px', color: 'var(--text-muted)' }}>
                        📍 {h.place
                              ? h.place
                              : h.has_location
                                ? `${(h.lat as number).toFixed(5)}, ${(h.lon as number).toFixed(5)}`
                                : 'No GPS supplied with this upload'}
                      </div>

                      <div style={{ fontSize: '10px', color: 'var(--text-muted)', opacity: 0.75 }}>
                        via {h.source}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Route Report & Groq AI Safety Advice Panel */}
        {routeReport && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            
            {/* Groq Advisor Banner */}
            <div className="glass-panel glass-panel-glow" style={{ padding: '20px', borderLeft: '4px solid var(--color-primary)' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
                <span style={{ fontSize: '12px', fontWeight: 700, color: 'var(--color-primary)', display: 'flex', alignItems: 'center', gap: '6px' }}>
                  <HelpCircle size={15} /> AegisRoad AI Co-Pilot
                </span>
                <button 
                  onClick={() => setIsAudioEnabled(!isAudioEnabled)}
                  style={{ background: 'transparent', border: 'none', color: isAudioEnabled ? 'var(--color-primary)' : 'var(--text-muted)', cursor: 'pointer' }}
                  title={isAudioEnabled ? "Mute audio alerts" : "Enable voice alerts"}
                >
                  <Volume2 size={16} />
                </button>
              </div>
              <p style={{ fontSize: '12.5px', color: 'var(--text-primary)', lineHeight: 1.45, fontStyle: 'italic' }}>
                "{routeReport.groq_advice}"
              </p>
              
              {!isNavigating ? (
                <button 
                  className="btn-primary" 
                  style={{ width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '6px', marginTop: '14px', padding: '8px 12px', fontSize: '12px' }}
                  onClick={startNavigation}
                >
                  <Play size={14} fill="white" /> Start Navigation Simulation
                </button>
              ) : (
                <button 
                  className="btn-secondary" 
                  style={{ width: '100%', color: 'var(--color-severe)', borderColor: 'rgba(244,63,94,0.3)', marginTop: '14px', padding: '8px 12px', fontSize: '12px' }}
                  onClick={stopNavigation}
                >
                  ✕ Terminate Navigation
                </button>
              )}
            </div>

            {/* Hazards breakdown list */}
            <div className="glass-panel" style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
              <div style={{ fontSize: '12px', fontWeight: 600, color: 'var(--text-muted)', textTransform: 'uppercase' }}>Hazard Inventory On route</div>
              
              <div style={{ display: 'flex', flexDirection: 'column', gap: '8px', maxHeight: '180px', overflowY: 'auto' }}>
                
                {/* Active Potholes list */}
                {routeReport.potholes.map((p, idx) => (
                  <div key={idx} style={{ display: 'flex', gap: '8px', alignItems: 'flex-start', background: 'rgba(0,0,0,0.15)', padding: '8px 12px', borderRadius: '8px', borderLeft: `3px solid ${p.color}` }}>
                    <AlertOctagon size={16} style={{ color: p.color, flexShrink: 0, marginTop: '2px' }} />
                    <div>
                      <div style={{ fontSize: '11px', fontWeight: 700, color: p.color }}>{p.severity} POTHOLE</div>
                      <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>Depth: {p.depth_cm}cm. {p.description.substring(0, 35)}...</div>
                    </div>
                  </div>
                ))}

                {/* Flood segments list */}
                {routeReport.flood_segments.map((f, idx) => {
                  if (!f.is_active) return null;
                  return (
                    <div key={idx} style={{ display: 'flex', gap: '8px', alignItems: 'flex-start', background: 'rgba(0,0,0,0.15)', padding: '8px 12px', borderRadius: '8px', borderLeft: `3px solid ${f.color}` }}>
                      <ShieldAlert size={16} style={{ color: f.color, flexShrink: 0, marginTop: '2px' }} />
                      <div>
                        <div style={{ fontSize: '11px', fontWeight: 700, color: f.color }}>{f.risk_level} FLOOD RISK</div>
                        <div style={{ fontSize: '11px', color: '#f3f4f6' }}>{f.road_name}</div>
                        <div style={{ fontSize: '10px', color: 'var(--text-muted)' }}>Elev: {f.elevation_m}m. drainage: {f.drainage_index*100}%</div>
                      </div>
                    </div>
                  );
                })}

                {routeReport.potholes.length === 0 && !routeReport.flood_segments.some(f => f.is_active) && (
                  <div style={{ padding: '16px 0', textAlign: 'center', fontSize: '12px', color: 'var(--text-muted)' }}>
                    No hazards detected along this route coordinate path.
                  </div>
                )}

              </div>
            </div>

          </div>
        )}

        {/* Critical Hazards Visualizer Image Gallery */}
        <div className="glass-panel" style={{ padding: '16px', display: 'flex', flexDirection: 'column', gap: '12px' }}>
          <div style={{ fontSize: '11px', color: 'var(--color-critical)', fontWeight: 700, textTransform: 'uppercase', display: 'flex', alignItems: 'center', gap: '6px' }}>
            <AlertOctagon size={14} /> Critical Hazards Visualizer
          </div>
          
          <div style={{ fontSize: '11px', color: 'var(--text-muted)' }}>
            Recent critical or severe hazard reports. Click a card to focus on the map.
          </div>

          <div style={{ 
            display: 'grid', 
            gridTemplateColumns: 'repeat(2, 1fr)', 
            gap: '10px', 
            maxHeight: '260px', 
            overflowY: 'auto',
            paddingRight: '2px'
          }}>
            {criticalHazards.length > 0 ? (
              criticalHazards.map((h) => (
                <div 
                  key={h.id} 
                  onClick={() => {
                    setMapCenter([h.lat, h.lng]);
                    triggerVoiceAlert(`Focusing map on ${h.severity} pothole.`);
                  }}
                  className="hover-scale"
                  style={{
                    background: 'rgba(0, 0, 0, 0.2)',
                    borderRadius: '8px',
                    border: '1px solid rgba(239, 68, 68, 0.15)',
                    overflow: 'hidden',
                    cursor: 'pointer',
                    display: 'flex',
                    flexDirection: 'column',
                    transition: 'transform 0.2s, border-color 0.2s'
                  }}
                >
                  <div style={{ height: '70px', width: '100%', background: 'rgba(255,255,255,0.05)', position: 'relative', display: 'flex', alignItems: 'center', justifyContent: 'center', overflow: 'hidden' }}>
                    {h.photo_url ? (
                      <img 
                        src={h.photo_url} 
                        alt="Hazard Thumbnail"
                        style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                      />
                    ) : (
                      <div style={{ width: '100%', height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', fontSize: '10px' }}>
                        <Image size={18} style={{ opacity: 0.5 }} />
                      </div>
                    )}
                    <span style={{ 
                      position: 'absolute', 
                      bottom: '4px', 
                      right: '4px', 
                      background: h.severity === 'CRITICAL' ? 'rgba(239, 68, 68, 0.85)' : 'rgba(249, 115, 22, 0.85)',
                      color: 'white',
                      fontSize: '8px',
                      fontWeight: 800,
                      padding: '1px 4px',
                      borderRadius: '3px'
                    }}>
                      {h.severity}
                    </span>
                  </div>
                  
                  <div style={{ padding: '6px', display: 'flex', flexDirection: 'column', gap: '2px' }}>
                    <div style={{ fontSize: '10px', fontWeight: 700, color: 'white', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      Pothole ({h.depth_cm}cm)
                    </div>
                    <div style={{ fontSize: '9px', color: 'var(--text-muted)', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                      {h.description || "No description provided."}
                    </div>
                    <div style={{ fontSize: '8px', color: 'var(--text-muted)', textAlign: 'right', marginTop: '2px' }}>
                      {new Date(h.created_at).toLocaleDateString()}
                    </div>
                  </div>
                </div>
              ))
            ) : (
              <div style={{ gridColumn: 'span 2', padding: '20px 0', textAlign: 'center', color: 'var(--text-muted)', fontSize: '11px' }}>
                No critical hazards reported.
              </div>
            )}
          </div>
        </div>

      </div>

      {/* Main Map Screen */}
      <div className="glass-panel" style={{ position: 'relative', height: '100%', overflow: 'hidden' }}>
        
        {/* Satellite Map Layer Switcher Top-Right */}
        <div style={{ position: 'absolute', top: '12px', right: '12px', zIndex: 1000, display: 'flex', gap: '6px' }}>
          <button 
            className={mapLayer === 'streets' ? 'btn-primary' : 'btn-secondary'}
            style={{ padding: '6px 12px', fontSize: '11px', borderRadius: '6px', border: '1px solid rgba(255,255,255,0.08)' }}
            onClick={() => setMapLayer('streets')}
          >
            Streets Map
          </button>
          <button 
            className={mapLayer === 'satellite' ? 'btn-primary' : 'btn-secondary'}
            style={{ padding: '6px 12px', fontSize: '11px', borderRadius: '6px', border: '1px solid rgba(255,255,255,0.08)' }}
            onClick={() => setMapLayer('satellite')}
          >
            Satellite View
          </button>
        </div>

        {/* HUD Flashing Danger Warning Overlay */}
        {isNavigating && hudAlert && (
          <div className="pulse-glow" style={{ 
            position: 'absolute', 
            top: '20px', 
            left: '50%', 
            transform: 'translateX(-50%)', 
            zIndex: 1000, 
            width: '90%',
            maxWidth: '500px',
            backgroundColor: 'rgba(10, 15, 29, 0.95)', 
            border: `2px solid ${hudAlert.severity === 'CRITICAL' ? '#ef4444' : '#f97316'}`, 
            color: 'white', 
            borderRadius: '16px', 
            boxShadow: `0 0 30px ${hudAlert.severity === 'CRITICAL' ? 'rgba(239, 68, 68, 0.6)' : 'rgba(249, 115, 22, 0.5)'}`,
            overflow: 'hidden',
            backdropFilter: 'blur(12px)',
            display: 'flex',
            flexDirection: 'column'
          }}>
            {/* Top alert bar */}
            <div style={{
              background: hudAlert.severity === 'CRITICAL' ? 'linear-gradient(90deg, #ef4444, #b91c1c)' : 'linear-gradient(90deg, #f97316, #ea580c)',
              padding: '10px 16px',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between'
            }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <ShieldAlert size={18} className="pulse-slow" />
                <span style={{ fontWeight: 850, fontSize: '12.5px', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
                  HUD Warning Alert
                </span>
              </div>
              <span className="code-font" style={{ fontSize: '11px', fontWeight: 800, background: 'rgba(0,0,0,0.3)', padding: '2px 8px', borderRadius: '4px', border: '1px solid rgba(255,255,255,0.2)' }}>
                {hudAlert.severity} {hudAlert.type === 'pothole' ? 'POTHOLE' : 'FLOOD'}
              </span>
            </div>

            {/* Content body split */}
            <div style={{ padding: '16px', display: 'flex', flexDirection: 'column', gap: '10px' }}>
              
              {/* Severity & Depth / Risk Level */}
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', borderBottom: '1px solid rgba(255,255,255,0.06)', paddingBottom: '8px' }}>
                <span style={{ fontSize: '14px', fontWeight: 800, color: hudAlert.severity === 'CRITICAL' ? '#fca5a5' : '#fed7aa' }}>
                  {hudAlert.severity} {hudAlert.type === 'pothole' ? 'POTHOLE' : 'ZONE'}
                </span>
                {hudAlert.type === 'pothole' && hudAlert.depth_cm && (
                  <span className="code-font" style={{ fontSize: '13px', fontWeight: 700, color: '#f3f4f6' }}>
                    Depth: {hudAlert.depth_cm} cm
                  </span>
                )}
              </div>

              {/* Warning Details */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '2px' }}>
                <span style={{ fontSize: '9.5px', color: 'var(--text-muted)', fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  Warning Details
                </span>
                <span style={{ fontSize: '12px', color: '#e5e7eb', lineHeight: 1.4 }}>
                  {hudAlert.details || hudAlert.message}
                </span>
              </div>

              {/* Safety Instructions */}
              {hudAlert.instruction && (
                <div style={{ 
                  marginTop: '4px',
                  background: 'rgba(255, 255, 255, 0.04)', 
                  borderLeft: `3px solid ${hudAlert.severity === 'CRITICAL' ? '#ef4444' : '#f97316'}`,
                  padding: '8px 12px', 
                  borderRadius: '4px' 
                }}>
                  <div style={{ fontSize: '9px', color: hudAlert.severity === 'CRITICAL' ? '#fca5a5' : '#fed7aa', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '2px' }}>
                    Safety Instruction
                  </div>
                  <div style={{ fontSize: '11.5px', fontWeight: 600, color: '#ffffff' }}>
                    {hudAlert.instruction}
                  </div>
                </div>
              )}

              {/* Upvote & Clear Verification Buttons */}
              {hudAlert.type === 'pothole' && hudAlert.id && (
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '8px', marginTop: '10px', paddingTop: '10px', borderTop: '1px solid rgba(255,255,255,0.06)' }}>
                  <button 
                    onClick={() => upvoteHazard(hudAlert.id!)}
                    className="btn-secondary"
                    style={{ padding: '6px 8px', fontSize: '11px', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '4px', background: 'rgba(16, 185, 129, 0.12)', border: '1px solid rgba(16, 185, 129, 0.25)', color: 'var(--color-safe)' }}
                  >
                    Still There 👍
                  </button>
                  <button 
                    onClick={() => clearHazard(hudAlert.id!)}
                    className="btn-secondary"
                    style={{ padding: '6px 8px', fontSize: '11px', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '4px', background: 'rgba(239, 68, 68, 0.12)', border: '1px solid rgba(239, 68, 68, 0.25)', color: 'var(--color-critical)' }}
                  >
                    Cleared 🛠️
                  </button>
                </div>
              )}

            </div>
          </div>
        )}

        {/* HUD Simulator Speedo Overlay */}
        {isNavigating && vehiclePosition && (
          <div style={{ 
            position: 'absolute', 
            bottom: '20px', 
            left: '20px', 
            zIndex: 1000, 
            background: 'rgba(10, 15, 29, 0.85)',
            border: '1px solid var(--glass-border)',
            padding: '16px', 
            borderRadius: '12px',
            display: 'flex',
            gap: '16px',
            alignItems: 'center',
            boxShadow: '0 8px 32px rgba(0,0,0,0.5)',
            backdropFilter: 'blur(8px)'
          }}>
            <div style={{ textAlign: 'center' }}>
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600 }}>SPEED</div>
              <div className="code-font" style={{ fontSize: '24px', fontWeight: 800, color: 'var(--color-primary)' }}>55 <span style={{ fontSize: '11px', fontWeight: 400 }}>km/h</span></div>
            </div>
            <div style={{ height: '30px', width: '1px', backgroundColor: 'rgba(255,255,255,0.1)' }}></div>
            <div>
              <div style={{ fontSize: '10px', color: 'var(--text-muted)', fontWeight: 600 }}>GPS POSITION</div>
              <div className="code-font" style={{ fontSize: '11px', color: 'white' }}>{vehiclePosition.lat.toFixed(5)}, {vehiclePosition.lng.toFixed(5)}</div>
            </div>
          </div>
        )}

        {/* Leaflet Map Container */}
        <MapContainer 
          center={mapCenter} 
          zoom={14} 
          style={{ height: '100%', width: '100%', background: '#0f172a' }}
        >
          {/* Change view controller dynamically */}
          <ChangeView center={mapCenter} zoom={14} />

          {/* Standard Streets Tile layer */}
          {mapLayer === 'streets' && (
            <TileLayer
              attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
              url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
              className="map-streets-layer"
            />
          )}

          {/* Esri World Imagery Satellite layer.
              World_Imagery is bare aerial photography with no place names or
              road lines, which makes it useless for locating a reported hazard
              on its own. The two Reference layers are transparent overlays that
              put street names and road geometry back on top of the imagery —
              together they give the hybrid view users expect from "satellite".
              Order matters: these render after the imagery so they sit above it. */}
          {mapLayer === 'satellite' && (
            <>
              <TileLayer
                attribution='Tiles &copy; Esri &mdash; Source: Esri, i-cubed, USDA, USGS, AEX, GeoEye, Getmapping, Aerogrid, IGN, IGP, UPR-EGP, and the GIS User Community'
                url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                className="map-satellite-layer"
                maxZoom={19}
              />
              <TileLayer
                url="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}"
                className="map-satellite-labels"
                maxZoom={19}
              />
              <TileLayer
                url="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
                className="map-satellite-labels"
                maxZoom={19}
              />
            </>
          )}

          {/* Event handler to choose points */}
          <MapClickHandler />

          {/* Pothole database Markers */}
          {hazards.map((h) => (
            <Marker 
              key={h.id} 
              position={[h.lat, h.lng]} 
              icon={createGlowingIcon(h.color, 12)}
            >
              <Popup>
                <div style={{ color: 'var(--text-dark)', minWidth: '150px' }}>
                  <h4 style={{ margin: '0 0 6px 0', fontSize: '13px', color: h.color, fontWeight: 700 }}>
                    {h.severity} Pothole
                  </h4>
                  <p style={{ margin: '0 0 8px 0', fontSize: '11px' }}>{h.description}</p>
                  <div style={{ fontSize: '10px', color: '#666' }}>
                    <div>Depth: {h.depth_cm}cm</div>
                    <div>Created: {new Date(h.created_at).toLocaleDateString()}</div>
                  </div>
                  {h.photo_url && (
                    <img 
                      src={h.photo_url} 
                      alt="pothole snapshot" 
                      style={{ width: '100%', height: '80px', objectFit: 'cover', borderRadius: '4px', marginTop: '8px' }} 
                    />
                  )}
                </div>
              </Popup>
            </Marker>
          ))}

          {/* POIs along the selected from → to route (temple, hospital, hotel, traffic, flood, pothole) */}
          {routePOIs.map((poi) => (
            <Marker
              key={poi.id}
              position={[poi.lat, poi.lng]}
              icon={createPOIIcon(poi.icon, poi.iconColor)}
            >
              <Popup>
                <div style={{ color: 'var(--text-dark)', minWidth: '200px' }}>
                  <h4 style={{ margin: '0 0 6px 0', fontSize: '13px', color: poi.iconColor, fontWeight: 700 }}>
                    {poi.icon} {poi.name}
                  </h4>
                  <div style={{ fontSize: '10px', color: 'var(--text-muted)', marginBottom: '8px' }}>
                    {poi.category} · {Math.round(poi.distanceFromRoute)} m off route
                  </div>
                  <p style={{ margin: '0 0 8px 0', fontSize: '11px' }}>{poi.description}</p>
                  <img
                    src={poi.photo_url}
                    alt={`${poi.name} image`}
                    style={{ width: '100%', height: '120px', objectFit: 'cover', borderRadius: '6px', marginTop: '8px' }}
                  />
                </div>
              </Popup>
            </Marker>
          ))}

          {/* Seeded Flood / Satellite Vulnerability segments */}
          {floodSegments.map((f, idx) => (
            <Marker
              key={idx}
              position={[f.lat, f.lng]}
              icon={createGlowingIcon(f.color, 16)}
            >
              <Popup>
                <div style={{ color: 'var(--text-dark)', minWidth: '160px' }}>
                  <h4 style={{ margin: '0 0 6px 0', fontSize: '13px', color: f.color, fontWeight: 700 }}>
                    {f.road_name}
                  </h4>
                  <p style={{ margin: '0 0 6px 0', fontSize: '11px', fontWeight: 600 }}>
                    Flood Risk: {f.risk_level}
                  </p>
                  <p style={{ margin: '0 0 8px 0', fontSize: '10px', color: '#444' }}>
                    {f.description}
                  </p>
                  <div style={{ fontSize: '10px', color: '#666', borderTop: '1px solid #ddd', paddingTop: '4px' }}>
                    <div>Elevation: {f.elevation_m}m</div>
                    <div>Drainage Capacity: {f.drainage_index*100}%</div>
                  </div>
                </div>
              </Popup>
            </Marker>
          ))}

          {/* Route path polyline */}
          {availableRoutes.length > 0 ? (
            availableRoutes.map((r) => {
              const isSelected = r.index === selectedRouteIndex;
              return (
                <Polyline 
                  key={r.index}
                  positions={r.coordinates.map((c: { lat: number; lng: number }) => [c.lat, c.lng])} 
                  color={isSelected ? "var(--color-primary)" : "rgba(255, 255, 255, 0.35)"} 
                  weight={isSelected ? 6 : 4} 
                  opacity={isSelected ? 0.8 : 0.45}
                  dashArray={isSelected ? undefined : "5, 10"}
                  eventHandlers={{
                    click: () => {
                      selectRoute(r.index);
                    }
                  }}
                />
              );
            })
          ) : (
            routeCoordinates.length > 0 && (
              <Polyline 
                positions={routeCoordinates.map(c => [c.lat, c.lng])} 
                color="var(--color-primary)" 
                weight={5} 
                opacity={0.8}
              />
            )
          )}

          {/* Start Point Marker */}
          {startPoint && (
            <Marker position={[startPoint.lat, startPoint.lng]} icon={createGlowingIcon('var(--color-safe)', 14)}>
              <Popup><span style={{ color: 'var(--text-dark)' }}>Start Coordinate Point</span></Popup>
            </Marker>
          )}

          {/* Destination Point Marker */}
          {endPoint && (
            <Marker position={[endPoint.lat, endPoint.lng]} icon={createGlowingIcon('var(--color-critical)', 14)}>
              <Popup><span style={{ color: 'var(--text-dark)' }}>Destination Point</span></Popup>
            </Marker>
          )}

          {/* Animated moving vehicle */}
          {isNavigating && vehiclePosition && (
            <Marker position={[vehiclePosition.lat, vehiclePosition.lng]} icon={vehicleIcon} />
          )}

        </MapContainer>
      </div>

    </div>
  );
};
export default RoadMap;
