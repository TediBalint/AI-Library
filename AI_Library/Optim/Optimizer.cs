using AI_Library.Model.Engine;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Optim
{
	public abstract class Optimizer
	{
		protected List<Value> parameters;
		public double lr;
		protected Regularization regularization;
		private GradClipping gradClipping;
		private double grad_limit;
		protected Optimizer(
			List<Value> _parameters, double _lr, 
			Regularization _regularization, 
			GradClipping _gradClipping, double _grad_limit
		)
		{
			parameters = _parameters;
			lr = _lr;
			regularization = _regularization;
			gradClipping = _gradClipping;
			grad_limit = _grad_limit;
		}
		public void PrintParameters()
		{
			foreach (Value param in parameters) Console.WriteLine(param);
		}
		public virtual void step()
		{
			if (gradClipping == GradClipping.L2) L2GradClip();
			else if(gradClipping == GradClipping.Simple) SimpleGradClip();
		}
		public void zero_grad()
		{
			foreach (Value param in parameters)
			{
				param.grad = 0.0;
			}
		}
		public void SimpleGradClip()
		{
			
			foreach (Value param in parameters)
			{
				if (param.grad > grad_limit) param.grad = grad_limit;
				else if (param.grad < -grad_limit) param.grad = -grad_limit;
			}
		}
		public void L2GradClip()
		{
			double mult = grad_limit/L2Norm;
			foreach (Value param in parameters)
			{
				if (param.grad > grad_limit) param.grad *= mult;
				else if (param.grad < -grad_limit) param.grad *= mult;
			}
		}
		protected double L2Norm
		{
			get
			{
				double output = 0;
				foreach (Value param in parameters) if (param.label == "w") output += param.data * param.data;
				return output;
			}
		}
		protected double L1Norm
		{
			get
			{
				double output = 0;
				foreach (Value param in parameters) if (param.label == "w") output += param.data;
				return output;
			}
		}
	}
	public enum Regularization
	{
		None,
		L1,
		L2
	};
	public enum GradClipping
	{
		None,
		L2,
		Simple
	}
}
