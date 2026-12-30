% Generate reference data for the Python port of AMIOBJ (numerical core).
%
% Run from MATLAB (or: matlab -batch "make_core_fixtures") in this folder.
% Writes ../full_fixtures/core_fixtures.mat (plain structs, -v7) which is read by
% tests/ami/ami_core_test.py.  Indices saved here are 1-based (MATLAB).

thisdir = fileparts(mfilename('fullpath'));
amidir = getenv('AMIOBJ_DIR');  % folder of the MATLAB AMIOBJ code (set before running)
if isempty(amidir), error('Set the environment variable AMIOBJ_DIR to the MATLAB AMIOBJ folder'); end
outdir = fullfile(thisdir,'..','full_fixtures'); if ~exist(outdir,'dir'), mkdir(outdir); end
addpath(amidir);
addpath(fullfile(amidir,'..','EMAfun'));

load(fullfile(amidir,'Tutorial','ffbeam_20input_MIMO.mat'),'H','fs');
ws = 2*pi*fs(:);

F = struct();
F.ws = ws;

% Object that carries the sizes/settings the class methods need
obj = AMIOBJ();
obj.S = AMIG_def_opts;
[obj.D.Nf, obj.D.No, obj.D.Ni] = size(H);

%% Composite FRF and peak finding
Hc = comp_FRF(H);
F.Hc = Hc;
cases = {0.707,0,[]; 0.5,3,[]; 10,0,[]; 0,0,[]};
for k = 1:size(cases,1)
    [lb,ub,wf,wp] = ami_findpeak(Hc,ws,cases{k,1},cases{k,2},cases{k,3});
    F.findpeak(k).num_pts = cases{k,1};
    F.findpeak(k).np = cases{k,2};
    F.findpeak(k).out = [lb,ub,wf,wp(1)];
end
% Search near a previous eigenvalue (2nd bending mode region)
[~,ip] = max(Hc(ws/2/pi > 600 & ws/2/pi < 800));
iband = find(ws/2/pi > 600,1) - 1 + ip;
lam_prev = -0.002*ws(iband) + 1i*ws(iband)*1.001;
[lb,ub,wf,wp] = ami_findpeak(Hc,ws,0.707,0,lam_prev);
F.findpeak_lam.lam_prev = lam_prev;
F.findpeak_lam.out = [lb,ub,wf,wp(1)];

%% SDOF fits on the highest peak
[lb,ub] = ami_findpeak(Hc,ws,0.707,0,[]);
F.band1 = [lb,ub];
Hpeak = H(lb:ub,:,:); wpeak = ws(lb:ub);
for dva = 'DVA'
    obj.S.DVA = dva;
    [mp,A] = rfpm(obj,Hpeak,wpeak,1);
    F.(['rfpm_',dva]).mode_params = mp; F.(['rfpm_',dva]).A_fit = A;
end
obj.S.DVA = 'A';
obj.S.NumeratorTerms = 1;
[mp,A] = rfpm(obj,Hpeak,wpeak,1);
F.rfpm_NT1.mode_params = mp; F.rfpm_NT1.A_fit = A;
obj.S.NumeratorTerms = 0;

[mp,A] = cf_msa(obj,Hpeak,wpeak);
F.cf_msa_1.mode_params = mp; F.cf_msa_1.A_fit = A;
obj.S.MaxFitStepIter = 5;
[mp,A] = cf_msa(obj,Hpeak,wpeak);
F.cf_msa_5.mode_params = mp; F.cf_msa_5.A_fit = A;
obj.S.MaxFitStepIter = 1;

[mp,A] = rfpm_real(obj,Hpeak,wpeak,1);
F.rfpm_real.mode_params = mp; F.rfpm_real.A_fit = A;

[mp,A] = rfpm(obj,Hpeak,wpeak,1);
[Ar,SR] = ami_resreduce(obj,A,mp);
F.resreduce.A_in = A; F.resreduce.A_out = Ar; F.resreduce.SR = SR;

%% MDOF fits on a wider band containing two peaks
b2 = find(ws/2/pi > 100 & ws/2/pi < 900);
F.band2 = [b2(1), b2(end)];
for nm = [2,3]
    [mp,A] = ssi_fd_amig(obj,H(b2,:,:),ws(b2),nm,'sub');
    F.(['ssi_',num2str(nm)]).mode_params = mp; F.(['ssi_',num2str(nm)]).A_fit = A;
    [mp,A] = rfpm(obj,H(b2,:,:),ws(b2),nm);
    F.(['rfpm_m',num2str(nm)]).mode_params = mp; F.(['rfpm_m',num2str(nm)]).A_fit = A;
end

%% RFP_extract_residues directly
den = [1, 0.3, 5.2, 0.4, 4];          % two complex pairs
num = [0.1 0.2; 1 -0.5; 0.3 2; 1 1];  % 2 outputs, descending powers
[Am,Ex,ls] = RFP_extract_residues(den,num);
F.rfpext.den = den; F.rfpext.num = num;
F.rfpext.A = Am; F.rfpext.Ex = Ex; F.rfpext.lam = ls;

%% Models
lam = F.ssi_3.mode_params(:,3); A = F.ssi_3.A_fit;
wsub = ws(1:10:end);
F.models.lam = lam; F.models.A = A; F.models.ws = wsub;
LRUR = zeros(2,size(A,2),size(A,3)); LRUR(1,:,:) = 1e3*(1+1i); LRUR(2,:,:) = 1e-4*(2-1i);
F.models.LRUR = LRUR;
for dva = 'DVA'
    F.models.(['s_',dva]) = ss_model(lam,A,wsub,dva,'s');
    F.models.(['i_',dva]) = ss_model(lam,A,wsub,dva,'i');
    F.models.(['lrur_',dva]) = ss_model(lam,A,wsub,dva,'s',LRUR);
    F.models.(['lrur_only_',dva]) = ss_model([],[],wsub,dva,'s',LRUR);
end
B = 0.3*conj(A);
F.models.B = B;
for dva = 'DVA'
    F.models.(['csd_s_',dva]) = csd_model(lam,A,B,wsub,dva,'s');
    F.models.(['csd_i_',dva]) = csd_model(lam,A,B,wsub,dva,'i');
end

%% OMA fit on synthetic spectra
lam1 = -0.01*2*pi*50 + 1i*2*pi*50;
A1 = reshape([1+0.2i, -0.5+0.1i, 0.8-0.3i],1,3,1);
B1 = reshape([0.2-0.1i, 0.1+0.05i, -0.3+0.2i],1,3,1);
woma = 2*pi*linspace(45,55,81).';
G = csd_model(lam1,A1,B1,woma,'D','s');
objo = AMIOBJ(); objo.S = AMIG_def_opts; objo.S.OMA = true; objo.S.DVA = 'D';
objo.D.No = 3; objo.D.Ni = 1; objo.D.Nf = numel(woma);
[mp,A,Bf] = rfpm(objo,G,woma,1);
F.oma.G = G; F.oma.ws = woma; F.oma.mode_params = mp; F.oma.A_fit = A; F.oma.B_fit = Bf;

%% Utilities
F.mfrfcond = mfrfcond(Hpeak, F.rfpm_A.A_fit);
F.lms = LMS_sum_FRFs(Hpeak);
[S,U,V] = CMIF(permute(Hpeak,[2,3,1]));
F.cmif.S = S; F.cmif.U = U; F.cmif.V = V;
F.res2real = res2real(F.ssi_3.A_fit);

%% Upper residual estimate (find_ur_ami)
Hs = H(1:8:end,:,:); wss = ws(1:8:end);
Xm = ss_model(F.ssi_3.mode_params(:,3),F.ssi_3.A_fit,wss,'A','s');
F.ur.H = Hs - Xm; F.ur.ws = wss;
F.ur.LRUR = find_ur_ami(Hs - Xm, wss, 0.25);
close all

save(fullfile(outdir,'core_fixtures.mat'),'-struct','F','-v7');
disp('Saved core_fixtures.mat');
