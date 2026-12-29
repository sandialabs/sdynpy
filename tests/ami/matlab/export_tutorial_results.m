% Export the modes in Tutorial/AMI_Ident_Results.mat (an AMIOBJ object, which
% scipy cannot read) to plain structs in ../full_fixtures/tutorial_results.mat.

thisdir = fileparts(mfilename('fullpath'));
amidir = getenv('AMIOBJ_DIR');  % folder of the MATLAB AMIOBJ code (set before running)
if isempty(amidir), error('Set the environment variable AMIOBJ_DIR to the MATLAB AMIOBJ folder'); end
outdir = fullfile(thisdir,'..','full_fixtures'); if ~exist(outdir,'dir'), mkdir(outdir); end
addpath(amidir); addpath(fullfile(amidir,'..','EMAfun'));

tmp = load(fullfile(amidir,'Tutorial','AMI_Ident_Results.mat'));
fn = fieldnames(tmp); AMID = tmp.(fn{1});
R.mode_store = AMID.M.mode_store;
R.A_store = AMID.M.A_store;
R.m_bands = AMID.M.m_bands;
R.S = AMID.S;
if isfield(AMID.S,'flabel'); R.S = rmfield(R.S,{'flabel','fl2'}); end
save(fullfile(outdir,'tutorial_results.mat'),'-struct','R','-v7');
disp(R.mode_store(:,1:2)./[2*pi,1]);
