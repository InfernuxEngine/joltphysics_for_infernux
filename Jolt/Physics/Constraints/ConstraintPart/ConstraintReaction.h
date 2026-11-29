// Jolt Physics Library (https://github.com/jrouwe/JoltPhysics)
// SPDX-FileCopyrightText: 2026 Infernux contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <Jolt/Core/Memory.h>
#include <Jolt/Math/Vec3.h>
#include <memory>

JPH_NAMESPACE_BEGIN

/// Optional observation storage for a concrete constraint's velocity solver.
/// Impulses are in world space and act on body 2 (opposite on body 1). Angular
/// impulse is the pure couple, excluding the linear impulse's moment about COM.
/// The sample includes warm start and all velocity iterations, but no position
/// stabilization. Divide by the solved substep dt for force and torque.
///
/// Configure outside Update. Read at a completed solver/substep boundary before
/// the next SetupVelocityConstraint. Capture precedes position correction so
/// its axis changes cannot rotate the recorded velocity reaction. With no
/// position iterations, the getter captures lazily using the velocity axes.
/// Sleeping/disabled constraints retain their last solved sample. Enabling,
/// ResetWarmStart and RestoreState clear the sample; diagnostics are not part
/// of the saved solver state.
class ConstraintReaction
{
public:
	JPH_OVERRIDE_NEW_DELETE

	static void					SetEnabled(std::unique_ptr<ConstraintReaction> &ioReaction, bool inEnabled)
	{
		if (inEnabled)
		{
			if (!ioReaction)
				ioReaction.reset(new ConstraintReaction);
		}
		else
			ioReaction.reset();
	}

	void						BeginSubstep()
	{
		mPending = true;
		mFresh = true;
	}

	/// Discard an unaccepted update without changing warm-start state or the last captured vectors.
	void						Discard()
	{
		mPending = mFresh = false;
	}

	/// Consume freshness only; the ordinary getters can still inspect the last captured vectors.
	bool						Take(Vec3 &outLinearImpulse, Vec3 &outAngularImpulse)
	{
		if (!mFresh)
			return false;
		outLinearImpulse = mLinearImpulse;
		outAngularImpulse = mAngularImpulse;
		mFresh = false;
		return true;
	}

	void						Reset()
	{
		mPending = mFresh = false;
		mLinearImpulse = mAngularImpulse = Vec3::sZero();
	}

	bool						mPending = false;
	bool						mFresh = false;
	Vec3						mLinearImpulse = Vec3::sZero();
	Vec3						mAngularImpulse = Vec3::sZero();
};

JPH_NAMESPACE_END
