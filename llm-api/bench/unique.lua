-- wrk script: every request asks something new, so neither cache can answer it.
local n, id = 0, 0
local threads = 0
function setup(t) t:set("id", threads); threads = threads + 1 end
function init() math.randomseed(os.time() + id); run = math.random(1, 1e9) end
request = function()
  n = n + 1
  local q = string.format('{"question":"How much is outstanding for Kestrel Foods - ref %d.%d.%d"}', run, id, n)
  return wrk.format("POST", "/v1/assist", {["Authorization"] = "Bearer demo-tenant1-bench",
                    ["Content-Type"] = "application/json"}, q)
end
