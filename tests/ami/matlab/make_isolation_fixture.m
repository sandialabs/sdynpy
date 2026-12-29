% Step 2 of the isolation cross-check (run make_isolation_fixture.py first).
% Loads the Python subtraction result (struct AMIS), runs the MATLAB
% ami_isolate on it and saves the result to ../full_fixtures/ml_isolation.mat.
% This also checks that Python-written restart files work in MATLAB.

thisdir = fileparts(mfilename('fullpath'));
amidir = getenv('AMIOBJ_DIR');  % folder of the MATLAB AMIOBJ code (set before running)
if isempty(amidir), error('Set the environment variable AMIOBJ_DIR to the MATLAB AMIOBJ folder'); end
outdir = fullfile(thisdir,'..','full_fixtures'); if ~exist(outdir,'dir'), mkdir(outdir); end
addpath(amidir); addpath(fullfile(amidir,'..','EMAfun'));

tmp = load(fullfile(outdir,'py_subtraction.mat'));
obj = AMIOBJ(tmp.AMIS);
ami_setup_display(obj);
ami_isolate(obj);

AMIS = struct('D',obj.D,'M',obj.M,'S',obj.S);
AMIS.D = rmfield(AMIS.D, intersect(fieldnames(AMIS.D), {'X','Xc'}));
save(fullfile(outdir,'ml_isolation.mat'),'AMIS','-v7');
disp(obj.M.mode_store(:,1:2)./[2*pi,1]);
close all
