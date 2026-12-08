import React from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

interface ErrorBoundaryProps {
  children: React.ReactNode;
  scope?: string;
  onReset?: () => void;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<ErrorBoundaryProps, ErrorBoundaryState> {
  constructor(props: ErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || 'An unexpected rendering error occurred.',
    };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error(`[ErrorBoundary:${this.props.scope || 'app'}]`, error, info.componentStack);
  }

  handleRetry = (): void => {
    this.setState({ hasError: false, message: '' });
    this.props.onReset?.();
  };

  render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div className="p-6 max-w-2xl mx-auto my-8 bg-white border border-[#DDDDDD] rounded-md">
          <div className="flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-[#C62828] shrink-0 mt-0.5" />
            <div className="min-w-0 flex-1">
              <h2 className="text-base font-semibold text-[#303030]">
                Unable to render {this.props.scope || 'this view'}
              </h2>
              <p className="mt-1 text-sm text-[#666666]">
                A client-side error prevented this section from displaying. Your database and project state remain unaffected.
              </p>
              <pre className="mt-3 p-3 text-xs font-mono bg-[#F5F5F5] border border-[#DDDDDD] rounded text-[#C62828] overflow-x-auto whitespace-pre-wrap">
                {this.state.message}
              </pre>
              <div className="mt-4 flex items-center gap-2">
                <button
                  type="button"
                  onClick={this.handleRetry}
                  className="btn-brand inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-xs cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  Retry view
                </button>
                <button
                  type="button"
                  onClick={() => window.location.reload()}
                  className="btn-secondary inline-flex items-center gap-1.5 px-3 py-1.5 rounded text-xs cursor-pointer"
                >
                  Reload application
                </button>
              </div>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
