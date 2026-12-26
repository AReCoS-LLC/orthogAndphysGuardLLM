classdef testOrthogPhysGuardGate < matlab.unittest.TestCase
%TESTORTHOGPHYSGUARDGATE Standard MATLAB unit test class for inline physguard: equations.
%
% Drop this file into any MATLAB repository's tests/ folder and add inline
% `% physguard: ...` tags above critical physical equations in `.m`, `.tex`,
% or `.md` files. Requires `orthog-physguard` on PATH (`pip install -e ...`).

    properties (Constant)
        TargetPaths = {'.'};
        StrictMode = false;
    end

    methods (Test)
        function testInlinePhysicsGate(testCase)
            repoRoot = fileparts(fileparts(mfilename('fullpath')));
            quotedTargets = cellfun(@(p) sprintf('"%s"', fullfile(repoRoot, p)), ...
                testCase.TargetPaths, 'UniformOutput', false);
            strictFlag = '';
            if testCase.StrictMode
                strictFlag = ' --strict';
            end
            cmd = sprintf('python -m orthog_physguard gate %s%s --format text', ...
                strjoin(quotedTargets, ' '), strictFlag);
            [status, output] = system(cmd);
            testCase.verifyEqual(status, 0, ...
                sprintf('Orthog-PhysGuard gate failed (exit %d):\n%s', status, output));
        end
    end
end
